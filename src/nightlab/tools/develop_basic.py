"""`basic` develop tool: LibRaw demosaic, auto exposure, filmic curve, sRGB, denoise."""

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from nightlab.onnx_runtime import get_session
from nightlab.tools.base import ToolContext, check_unknown_options, is_nan
from nightlab.tools.exif import read_metadata
from nightlab.tools.imageio import F32, U16, check_pixels, from_float, write_tiff16
from nightlab.tools.lens import apply_lens_correction
from nightlab.tools.rawdenoise import (
    MODELS,
    ModelOutputError,
    TooLargeForModel,
    bayer_info,
    check_ai_size,
    denoise_bayer,
    denoise_linear,
    resolve_strength,
)

log = logging.getLogger(__name__)

GAIN_MIN = 0.125  # -3 EV
GAIN_MAX = 8.0  # +3 EV
SATURATION = 1.08
_LUMA = np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)  # BGR weights (Rec.709)


# ----------------------------------------------------------------------- pure maths
def luminance(bgr: F32) -> F32:
    """Rec.709 luminance of a BGR float image."""
    return np.asarray(bgr @ _LUMA, dtype=np.float32)


def auto_exposure(lin: F32, target_key: float) -> tuple[F32, float]:
    """Scale linear data so the geometric-mean luminance hits `target_key` (gain clamped)."""
    geo_mean = float(np.exp(np.mean(np.log(luminance(lin) + 1e-6))))
    gain = float(np.clip(target_key / max(geo_mean, 1e-9), GAIN_MIN, GAIN_MAX))
    return (lin * np.float32(gain)).astype(np.float32, copy=False), gain


def tonemap(lin: F32) -> F32:
    """Filmic curve (Narkowicz ACES fit) mapping scene-linear to display-linear [0, 1]."""
    x = np.maximum(lin, 0.0)
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    return np.clip(mapped, 0.0, 1.0).astype(np.float32, copy=False)


def srgb_encode(lin: F32) -> F32:
    """Linear [0, 1] to sRGB-encoded [0, 1]."""
    lin = np.clip(lin, 0.0, 1.0)
    encoded = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return encoded.astype(np.float32, copy=False)


def saturate(bgr: F32, factor: float) -> F32:
    """Scale chroma around luminance by `factor`."""
    y = luminance(bgr)[..., None]
    return np.clip(y + np.float32(factor) * (bgr - y), 0.0, 1.0).astype(np.float32, copy=False)


def denoise_strength(iso: int | None) -> int:
    """ISO to non-local-means strength `h` (0 = off); unknown ISO -> off."""
    if iso is None or iso <= 400:
        return 0
    if iso <= 800:
        return 3
    if iso <= 1600:
        return 4
    if iso <= 3200:
        return 6
    if iso <= 6400:
        return 8
    return 10


def denoise_u16(img: U16, h: int) -> U16:
    """Non-local-means denoise of a 16-bit BGR image.

    OpenCV's colour NLM works on 8-bit only. The 8-bit result is used to compute a
    correction (denoised minus quantised original) that is added to the untouched
    16-bit data, so tonal precision is preserved.
    """
    original8 = from_float(img.astype(np.float32) / 65535.0, np.uint8)
    denoised8 = cv2.fastNlMeansDenoisingColored(original8, None, h, h + 2, 7, 21)
    delta = (denoised8.astype(np.int32) - original8.astype(np.int32)) * 257
    corrected: U16 = np.clip(img.astype(np.int32) + delta, 0, 65535)
    return corrected.astype(np.uint16)


# ------------------------------------------------------------------------ raw decode
def crop_margins_after_flip(
    flip: int, width: int, height: int, left: int, top: int, crop_w: int, crop_h: int
) -> tuple[int, int, int, int]:
    """Margins (left, top, right, bottom) of the camera's default crop in a rotated image.

    `width`/`height` and the crop rectangle are in sensor orientation; `flip` is LibRaw's
    orientation code (0 none, 3 = 180, 5 = 90 CCW, 6 = 90 CW). Invalid or missing crop
    information yields zero margins.
    """
    right = width - left - crop_w
    bottom = height - top - crop_h
    if crop_w <= 0 or crop_h <= 0 or min(left, top, right, bottom) < 0:
        return (0, 0, 0, 0)
    if flip == 0:
        return (left, top, right, bottom)
    if flip == 3:
        return (right, bottom, left, top)
    if flip == 5:
        return (top, right, bottom, left)
    if flip == 6:
        return (bottom, left, top, right)
    return (0, 0, 0, 0)


def srgb_profile() -> bytes | None:
    """The sRGB ICC profile bundled with Pillow's lcms (None if unavailable)."""
    try:
        from PIL import ImageCms

        return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    except Exception:
        return None


@dataclass
class DecodedRaw:
    """A decoded RAW with what the AI denoise did: its parameters, a remark for the user, and
    whether the model could not be used (`fallback`: the caller should use the built-in one)."""

    image: F32
    applied: dict[str, Any] = field(default_factory=dict)
    hint: str | None = None
    fallback: bool = False


@dataclass
class _AiRequest:
    model: str
    strength: float
    applied: dict[str, Any] = field(default_factory=dict)
    #: set when the sensor has no Bayer filter: the image is denoised after demosaicing
    needs_linear: bool = False


def decode_raw(path: Path) -> F32:
    """Decode a RAW file to linear sRGB-primaries BGR float32 in [0, 1], upright.

    The result is cropped to the camera's default crop area (like the camera JPEG).
    """
    return _decode(path, None)


def decode_raw_ai(path: Path, model: str, strength: float) -> DecodedRaw:
    """Like `decode_raw`, with the AI raw denoise `model` ("nind" or "okeinla").

    A Bayer sensor is denoised on the CFA before demosaicing; any other sensor is denoised
    after demosaicing with the linear variant (RawNIND only). Where the model cannot be used
    the result says so (`fallback`) and the image is not denoised.
    """
    files = MODELS[model]
    request = _AiRequest(model, strength)
    image = _decode(path, request)
    if request.strength <= 0:
        return DecodedRaw(image, {"model": model, "variant": "none", "strength": 0.0})
    if not request.needs_linear:
        return DecodedRaw(image, request.applied)
    if files.linear is None:
        return DecodedRaw(
            image,
            {"model": model, "variant": "none", "strength": strength},
            f"{model} supports Bayer sensors only; used the built-in denoise instead",
            True,
        )
    session = get_session(files.catalogue, files.linear)
    image = denoise_linear(image, session, strength)
    return DecodedRaw(image, {"model": model, "variant": "linear", "strength": strength})


def _denoise_cfa(raw: Any, request: _AiRequest) -> None:
    """Denoise the CFA of an open RAW in place (Bayer sensors); mark other sensors."""
    info = bayer_info(raw)
    if info is None:
        request.needs_linear = True
        return
    session = get_session(MODELS[request.model].catalogue, MODELS[request.model].bayer)
    visible = raw.raw_image_visible
    visible[...] = denoise_bayer(np.asarray(visible), info, session, request.strength)
    request.applied = {"model": request.model, "variant": "bayer", "strength": request.strength}


def _decode(path: Path, request: _AiRequest | None) -> F32:
    import rawpy

    with rawpy.imread(str(path)) as raw:
        sizes = raw.sizes
        check_pixels(sizes.raw_width, sizes.raw_height, path.name)
        margins = crop_margins_after_flip(
            sizes.flip,
            sizes.width,
            sizes.height,
            sizes.crop_left_margin,
            sizes.crop_top_margin,
            sizes.crop_width,
            sizes.crop_height,
        )
        if request is not None:
            check_ai_size(sizes.raw_width, sizes.raw_height, path.name)
        if request is not None and request.strength > 0:
            _denoise_cfa(raw, request)
        rgb16 = raw.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            output_bps=16,
            gamma=(1, 1),
            output_color=rawpy.ColorSpace.sRGB,
            highlight_mode=rawpy.HighlightMode.Blend,
        )
    m_left, m_top, m_right, m_bottom = margins
    rgb16 = rgb16[m_top : rgb16.shape[0] - m_bottom, m_left : rgb16.shape[1] - m_right]
    bgr = np.ascontiguousarray(rgb16[:, :, ::-1])
    return (bgr.astype(np.float32) / np.float32(65535.0)).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------- tool
DEFAULT_VIGNETTING = 0.5


class BasicDevelop:
    name = "basic"
    steps = frozenset({"develop"})
    accepts = frozenset({"raw"})
    produces: str | None = "tiff"

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(
            options,
            {
                "target_key",
                "lens_correction",
                "lens_profiles",
                "vignetting",
                "denoise",
                "denoise_strength",
            },
        )
        if "lens_correction" in options and not isinstance(options["lens_correction"], bool):
            errors.append("lens_correction must be true or false")
        if "lens_profiles" in options and not _lens_profiles_ok(options["lens_profiles"]):
            errors.append(
                "lens_profiles must be a table of lens names and profile names, "
                'for example { "E PZ 16-50mm F3.5-5.6 OSS II" = "Sony E PZ 16-50mm OSS" }'
            )
        if "vignetting" in options:
            amount = options["vignetting"]
            if (
                isinstance(amount, bool)
                or not isinstance(amount, int | float)
                or not 0 <= amount <= 1
            ):
                errors.append("vignetting must be a number between 0 and 1")
        if "target_key" in options:
            value = options["target_key"]
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not 0 < value < 1
                or is_nan(value)
            ):
                errors.append("target_key must be a number between 0 and 1 (exclusive)")
        if "denoise" in options and options["denoise"] not in DENOISE_MODES:
            errors.append(f"denoise must be one of: {', '.join(DENOISE_MODES)}")
        if "denoise_strength" in options and not _strength_ok(options["denoise_strength"]):
            errors.append(
                "denoise_strength must be a number from 0 to 1, or a table of ISO limits "
                'to strengths such as {"1600" = 1.0, "6400" = 0.8}'
            )
        return errors

    def requirements_for(self, options: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
        """Lens correction needs `lensfunpy`; the AI denoise models need `onnxruntime` and
        their model files."""
        needs: dict[str, tuple[str, ...]] = {}
        packages = () if options.get("lens_correction", True) is False else ("lensfunpy",)
        model = options.get("denoise", "nlm")
        if model in MODELS:
            packages = (*packages, "onnxruntime")
            needs["models"] = (MODELS[model].catalogue,)
        if packages:
            needs["packages"] = packages
        return {key: needs[key] for key in ("packages", "models") if key in needs}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        target_key = float(ctx.options.get("target_key", 0.11))
        mode = str(ctx.options.get("denoise", "nlm"))
        meta = read_metadata(ctx.source_files)
        iso = meta.iso
        applied: dict[str, Any] = {"target_key": target_key}
        fallback_from: str | None = None
        if mode in MODELS:
            strength = resolve_strength(ctx.options.get("denoise_strength"), iso)
            try:
                decoded = decode_raw_ai(input_path, mode, strength)
            except (ModelOutputError, TooLargeForModel) as exc:
                decoded = DecodedRaw(
                    decode_raw(input_path),
                    {},
                    f"{mode}: {exc}; used the built-in denoise instead",
                    True,
                )
            lin = decoded.image
            if decoded.hint:
                ctx.add_hint(decoded.hint)
            if decoded.fallback:
                fallback_from, mode = mode, "nlm"
            else:
                applied["denoise"] = decoded.applied
        else:
            lin = decode_raw(input_path)
            if "denoise_strength" in ctx.options:
                ctx.add_hint(
                    f"denoise_strength has no effect with denoise = {mode!r} "
                    "(it applies to the AI models)"
                )
        lens = bool(ctx.options.get("lens_correction", True))
        if lens:
            corrected = apply_lens_correction(
                lin,
                meta,
                vignetting=float(ctx.options.get("vignetting", DEFAULT_VIGNETTING)),
                overrides=ctx.options.get("lens_profiles") or {},
            )
            if corrected.hint:
                ctx.add_hint(corrected.hint)
            lin = corrected.image
            # the report says what really happened, not what was asked for (#13)
            applied["lens_correction"] = corrected.profile is not None
            if corrected.profile:
                applied["lens_profile"] = corrected.profile
                if corrected.approximate:
                    applied["lens_profile_approximate"] = True
            else:
                applied["lens_correction_reason"] = corrected.hint or "no lens profile was used"
        else:
            applied["lens_correction"] = False
        exposed, gain = auto_exposure(lin, target_key)
        del lin
        applied["exposure_gain_ev"] = round(math.log2(gain), 3)
        ctx.logger.debug(
            "%s: auto exposure gain %.3f (%.2f EV)", ctx.photo_id, gain, math.log2(gain)
        )
        encoded = srgb_encode(tonemap(exposed))
        del exposed
        img16 = from_float(encoded, np.uint16)
        del encoded

        if mode == "nlm":
            if iso is None:
                ctx.logger.warning("%s: ISO unknown, denoise disabled", ctx.photo_id)
            strength_h = denoise_strength(iso)
            if strength_h:
                ctx.logger.debug("%s: denoise h=%d (ISO %s)", ctx.photo_id, strength_h, iso)
                img16 = denoise_u16(img16, strength_h)
            applied["denoise"] = {"model": "nlm", "h": strength_h}
            if fallback_from:
                applied["denoise"]["fallback_from"] = fallback_from
        elif mode == "none":
            applied["denoise"] = {"model": "none"}

        saturated = saturate(img16.astype(np.float32) / np.float32(65535.0), SATURATION)
        result = from_float(saturated, np.uint16)
        output = out_dir / f"{input_path.stem}.tif"
        write_tiff16(output, result, srgb_profile())
        ctx.add_applied(applied)
        return output


DENOISE_MODES = ("nlm", "nind", "okeinla", "none")


def _strength_ok(value: Any) -> bool:
    """A number from 0 to 1, or a non-empty table of ISO limits to such numbers."""

    def unit(number: Any) -> bool:
        return (
            not isinstance(number, bool)
            and isinstance(number, int | float)
            and not is_nan(number)
            and 0 <= number <= 1
        )

    if isinstance(value, dict):
        return bool(value) and all(
            isinstance(key, str)
            and key.isascii()
            and key.isdigit()
            and len(key) < 10
            and int(key) > 0
            and unit(number)
            for key, number in value.items()
        )
    return unit(value)


def _lens_profiles_ok(value: Any) -> bool:
    """Is `value` a table of lens names and profile names?"""
    if not isinstance(value, dict) or not value:
        return False
    return all(
        isinstance(name, str) and name.strip() and isinstance(profile, str) and profile.strip()
        for name, profile in value.items()
    )

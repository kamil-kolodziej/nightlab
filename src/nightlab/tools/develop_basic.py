"""`basic` develop tool: LibRaw demosaic, auto exposure, highlight recovery, filmic curve,
sRGB, denoise."""

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from nightlab import faces
from nightlab.onnx_runtime import get_session
from nightlab.tools.base import ToolContext, check_unknown_options, is_nan
from nightlab.tools.colour import from_oklab, luminance, saturate, srgb_encode, to_oklab
from nightlab.tools.exif import read_metadata
from nightlab.tools.highlights import recover_highlights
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
from nightlab.tools.sony_lens import read_correction

log = logging.getLogger(__name__)

GAIN_MIN = 0.125  # -3 EV
GAIN_MAX = 8.0  # +3 EV
SATURATION = 1.08
_TONEMAP_BLOCK = 1 << 14  # pixels


# ----------------------------------------------------------------------- pure maths
#: Where the mean luminance of the faces is aimed (scene-linear: about sRGB 0.58 after the curve).
FACE_KEY = 0.18
#: Largest share of the exposure decision that comes from the faces (the rest is whole-frame
#: metering). It is a weight on the log of the two gains: 0.6 puts the result 60 % of the way
#: (in EV) from the whole-frame gain to the gain that would put the faces at `FACE_KEY`.
FACE_WEIGHT = 0.6
#: The weight depends on how much of the frame the faces cover (the sum of their boxes): none
#: up to `FACE_AREA_MIN`, then rising linearly to the full `FACE_WEIGHT` at `FACE_AREA_FULL`, so a
#: small face in a big scene does not decide the exposure of the whole frame.
FACE_AREA_MIN = 0.001
FACE_AREA_FULL = 0.015
#: Clipping guard: the brightest 1 % of the frame (its 99th percentile) is not lifted above this
#: scene-linear level because of the faces, unless whole-frame metering already put it higher.
#: 1.0 is not display white: the filmic curve gives 0.80 there (sRGB about 0.91), so the guard
#: limits how far the highlights go into the shoulder of the curve.
HIGHLIGHT_LIMIT = 1.0
#: How much brighter (in EV) the copy is that faces are looked for on when none is found at the
#: whole-frame exposure, where a backlit face is darkest.
FACE_RETRY_EV = 2.0
#: Long side of the reduced copy the faces are detected on.
FACE_DETECT_SIDE = 1024
MAX_FACES = 5
#: Part of the face box that is measured (relative to the box): across and down.
FACE_CENTRE_X = (0.25, 0.75)
FACE_CENTRE_Y = (0.25, 0.75)


@dataclass(frozen=True)
class Exposure:
    """The gain chosen for an image and how it came about."""

    gain: float
    #: the gain whole-frame metering alone gives (`gain` without faces)
    whole_gain: float
    #: the weight the faces had (0 to `FACE_WEIGHT`; 0 without faces)
    face_weight: float = 0.0
    #: the clipping guard (not the gain limits) held the gain back
    limited: bool = False


def _whole_frame_ratio(luma: F32, target_key: float) -> float:
    """The gain that puts the geometric-mean luminance of `luma` at `target_key` (unclamped)."""
    return target_key / max(float(np.exp(np.mean(np.log(luma + 1e-6)))), 1e-9)


def face_weight(share: float) -> float:
    """The weight of faces that cover `share` of the frame: 0 up to `FACE_AREA_MIN`, rising
    linearly to `FACE_WEIGHT` at `FACE_AREA_FULL`."""
    ramp = (share - FACE_AREA_MIN) / (FACE_AREA_FULL - FACE_AREA_MIN)
    return FACE_WEIGHT * min(max(ramp, 0.0), 1.0)


def exposure_gain(
    lin: F32,
    target_key: float,
    face_mean: float | None = None,
    face_share: float = FACE_AREA_FULL,
) -> Exposure:
    """The gain for `lin`: the geometric-mean luminance goes to `target_key`. With `face_mean`
    (the mean scene-linear luminance of the faces, which cover `face_share` of the frame) the
    log-gain is moved `face_weight(face_share)` of the way towards the gain that puts the faces
    at `FACE_KEY`, but never so far that the brightest 1 % goes above `HIGHLIGHT_LIMIT` (or
    above where whole-frame metering put it). The gain is always within `GAIN_MIN`..`GAIN_MAX`."""
    luma = luminance(lin)
    whole_gain = float(np.clip(_whole_frame_ratio(luma, target_key), GAIN_MIN, GAIN_MAX))
    if face_mean is None:
        return Exposure(whole_gain, whole_gain)
    face = FACE_KEY / max(face_mean, 1e-6)
    weight = face_weight(face_share)
    wanted = math.exp((1 - weight) * math.log(whole_gain) + weight * math.log(face))
    highlights = max(float(np.percentile(luma, 99)), 1e-6)
    ceiling = max(HIGHLIGHT_LIMIT / highlights, whole_gain)
    unguarded = float(np.clip(wanted, GAIN_MIN, GAIN_MAX))
    gain = float(np.clip(min(wanted, ceiling), GAIN_MIN, GAIN_MAX))
    return Exposure(gain, whole_gain, weight, limited=gain < unguarded)


def auto_exposure(
    lin: F32, target_key: float, face_mean: float | None = None, face_share: float = FACE_AREA_FULL
) -> tuple[F32, float]:
    """Scale linear data by `exposure_gain`; returns the scaled data and the gain."""
    gain = exposure_gain(lin, target_key, face_mean, face_share).gain
    return (lin * np.float32(gain)).astype(np.float32, copy=False), gain


def _face_centre(face: faces.Face, height: int, width: int) -> tuple[slice, slice]:
    """The measured part of `face`, clipped to an image of that size (possibly empty)."""
    left = max(0, round(face.x + FACE_CENTRE_X[0] * face.w))
    right = min(width, round(face.x + FACE_CENTRE_X[1] * face.w))
    top = max(0, round(face.y + FACE_CENTRE_Y[0] * face.h))
    bottom = min(height, round(face.y + FACE_CENTRE_Y[1] * face.h))
    return slice(top, max(top, bottom)), slice(left, max(left, right))


def face_luminance(lin: F32, target_key: float) -> tuple[float, float] | None:
    """Mean scene-linear luminance of the faces in `lin` and the share of the frame their boxes
    cover, or None if there are no faces to use.

    Faces are found (YuNet, with the size rule of the other face edits) on a reduced copy
    shown the way the whole-frame exposure would develop it; if none is found there, once more
    on a copy lifted by `FACE_RETRY_EV`. Larger faces count more.
    """
    height, width = lin.shape[:2]
    factor = max(1.0, max(height, width) / FACE_DETECT_SIDE)
    small = lin
    if factor > 1.0:
        size = (max(1, round(width / factor)), max(1, round(height / factor)))
        small = cv2.resize(lin, size, interpolation=cv2.INTER_AREA)
    luma = luminance(small)
    gain = float(np.clip(_whole_frame_ratio(luma, target_key), GAIN_MIN, GAIN_MAX))
    for lift in (1.0, 2.0**FACE_RETRY_EV):
        preview = srgb_encode(tonemap(small * np.float32(gain * lift)))
        found = faces.usable(faces.detect(preview)[:MAX_FACES], preview.shape, faces.EDITED_FACES)
        if found:
            break
    total, count = 0.0, 0
    for face in found:
        window = luma[_face_centre(face, *luma.shape)]
        total += float(window.sum())
        count += window.size
    if not count:
        return None
    return total / count, sum(face.area for face in found) / (luma.shape[0] * luma.shape[1])


_faces_hint_given = False


def _hint_faces_missing(ctx: ToolContext) -> None:
    """One hint per run: the face model is not downloaded, exposure uses the whole frame."""
    global _faces_hint_given
    if not _faces_hint_given:
        _faces_hint_given = True
        ctx.add_hint(
            "faces not used for exposure: run `nightlab models download yunet` "
            "to meter exposure by faces"
        )


def tonemap(lin: F32) -> F32:
    """Filmic curve (Narkowicz ACES fit) mapping scene-linear BGR to display-linear [0, 1].

    The curve runs on each channel, which gives its contrast and saturation but turns hues
    (skin towards yellow). So the OkLab lightness and chroma of the curve's result are kept,
    and the hue is taken from the input.
    """
    pixels = lin.reshape(-1, 3)
    result = np.empty(pixels.shape, dtype=np.float32)
    # in blocks: the temporaries stay in the CPU cache, which is much faster on a large frame
    for start in range(0, len(pixels), _TONEMAP_BLOCK):
        block = slice(start, start + _TONEMAP_BLOCK)
        result[block] = _tonemap_block(pixels[block])
    return result.reshape(lin.shape)


def _tonemap_block(lin: F32) -> F32:
    """`tonemap` of an (N, 3) array."""
    x = np.maximum(lin, 0.0)
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    mapped = np.clip(mapped, 0.0, 1.0).astype(np.float32, copy=False)
    lab = to_oklab(mapped[:, ::-1])
    hue = to_oklab(x[:, ::-1])[:, 1:]
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    scale = chroma / np.maximum(np.hypot(hue[:, 0], hue[:, 1]), np.float32(1e-12))
    lab[:, 1:] = hue * scale[:, None]
    restored = np.clip(from_oklab(lab)[:, ::-1], 0.0, 1.0)
    # greys have no hue to restore: keep the curve's exact values, free of round-trip noise
    grey = (x[:, 0] == x[:, 1]) & (x[:, 1] == x[:, 2])
    return np.where(grey[:, None], mapped, restored).astype(np.float32, copy=False)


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
            {"target_key", "lens_correction", "vignetting", "denoise", "denoise_strength"},
        )
        if "lens_correction" in options and not isinstance(options["lens_correction"], bool):
            errors.append("lens_correction must be true or false")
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
        applied["lens_correction"] = False
        if ctx.options.get("lens_correction", True):
            # the RAW is passed on only when it has correction data to fall back on
            own_data = {} if read_correction(input_path) is None else {"raw": input_path}
            corrected = apply_lens_correction(
                lin,
                meta,
                vignetting=float(ctx.options.get("vignetting", DEFAULT_VIGNETTING)),
                **own_data,
            )
            if corrected.hint:
                ctx.add_hint(corrected.hint)
                applied["lens_correction_reason"] = corrected.hint
            if corrected.profile:
                applied["lens_correction"] = True
                applied["lens_profile"] = corrected.profile
            lin = corrected.image
        face_mean, face_share = None, 0.0
        if faces.available():
            metered = face_luminance(lin, target_key)
            if metered is not None:
                face_mean, face_share = metered
        else:
            _hint_faces_missing(ctx)
        exposure = exposure_gain(lin, target_key, face_mean, face_share)
        gain = exposure.gain
        exposed = (lin * np.float32(gain)).astype(np.float32, copy=False)
        del lin
        applied["exposure_gain_ev"] = round(math.log2(gain), 3)
        applied["face_weight"] = round(exposure.face_weight, 3)
        applied["face_gain_ev"] = round(math.log2(gain / exposure.whole_gain), 3)
        if exposure.limited:
            applied["face_gain_limited"] = True
        ctx.logger.debug(
            "%s: auto exposure gain %.3f (%.2f EV)", ctx.photo_id, gain, math.log2(gain)
        )
        exposed = recover_highlights(exposed)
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

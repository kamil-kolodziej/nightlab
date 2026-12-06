"""`basic` develop tool: LibRaw demosaic, auto exposure, filmic curve, sRGB, denoise."""

import logging
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from nightlab.tools.base import ToolContext, check_unknown_options
from nightlab.tools.exif import read_metadata
from nightlab.tools.imageio import F32, U16, check_pixels, from_float, write_tiff16
from nightlab.tools.lens import apply_lens_correction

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


def decode_raw(path: Path) -> F32:
    """Decode a RAW file to linear sRGB-primaries BGR float32 in [0, 1], upright.

    The result is cropped to the camera's default crop area (like the camera JPEG).
    """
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
        errors = check_unknown_options(options, {"target_key", "lens_correction", "vignetting"})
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
                or math.isnan(value)
            ):
                errors.append("target_key must be a number between 0 and 1 (exclusive)")
        return errors

    def requirements_for(self, options: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
        """Lens correction needs `lensfunpy` unless it is switched off."""
        return {} if options.get("lens_correction", True) is False else {"packages": ("lensfunpy",)}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        target_key = float(ctx.options.get("target_key", 0.11))
        lin = decode_raw(input_path)
        meta = read_metadata(ctx.source_files)
        if ctx.options.get("lens_correction", True):
            corrected = apply_lens_correction(
                lin, meta, vignetting=float(ctx.options.get("vignetting", DEFAULT_VIGNETTING))
            )
            if corrected.hint:
                ctx.add_hint(corrected.hint)
            lin = corrected.image
        exposed, gain = auto_exposure(lin, target_key)
        del lin
        ctx.logger.debug(
            "%s: auto exposure gain %.3f (%.2f EV)", ctx.photo_id, gain, math.log2(gain)
        )
        encoded = srgb_encode(tonemap(exposed))
        del exposed
        img16 = from_float(encoded, np.uint16)
        del encoded

        iso = meta.iso
        if iso is None:
            ctx.logger.warning("%s: ISO unknown, denoise disabled", ctx.photo_id)
        strength = denoise_strength(iso)
        if strength:
            ctx.logger.debug("%s: denoise h=%d (ISO %s)", ctx.photo_id, strength, iso)
            img16 = denoise_u16(img16, strength)

        saturated = saturate(img16.astype(np.float32) / np.float32(65535.0), SATURATION)
        result = from_float(saturated, np.uint16)
        output = out_dir / f"{input_path.stem}.tif"
        write_tiff16(output, result, srgb_profile())
        return output

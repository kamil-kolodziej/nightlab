"""`clahe` tool: contrast-limited adaptive histogram equalisation on the Lab L channel."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from nightlab.kinds import kind_of
from nightlab.tools.base import ToolContext, check_unknown_options, is_nan
from nightlab.tools.colour import luminance, srgb_decode
from nightlab.tools.imageio import (
    F32,
    Image3,
    from_float,
    read_icc_profile,
    read_image,
    to_float,
    write_jpeg,
    write_tiff16,
)

CLIP_LIMIT = 1.5
#: The L histogram is dense now, so CLAHE is stronger than before for the same blend. The
#: `amount` of `clahe` and the `contrast` of `sky` are multiplied by this before they reach
#: `apply_clahe`. Calibrated on a set of real photos, not on synthetic textures: the summed
#: local-contrast gain over the set at `amount` 0.5 matches the old CLAHE's. Skies get somewhat
#: more than before by design (the old CLAHE barely touched them). On synthetic textures the
#: new effect is about 2-4x the old one.
STRENGTH_SCALE = 0.65
DEFAULT_AMOUNT = 0.5
_LAB_EPSILON = (6.0 / 29.0) ** 3
_LAB_KAPPA_SLOPE = (29.0 / 6.0) ** 2 / 3.0
TILE_GRID = (8, 8)
INTERMEDIATE_JPEG_QUALITY = 95


def _lightness(bgr: F32) -> F32:
    """CIE L* (0-100) of a BGR float image from the Rec.709 luminance, in full float precision.

    OpenCV's float `BGR2Lab` gives a coarsely quantised L (a smooth sky has only a few hundred
    distinct values), which would leave the histogram below almost empty.
    """
    y = luminance(srgb_decode(bgr))
    f = np.where(y > _LAB_EPSILON, np.cbrt(y), _LAB_KAPPA_SLOPE * y + 16.0 / 116.0)
    return np.asarray(116.0 * f - 16.0, dtype=np.float32)


def apply_clahe(bgr: F32, amount: float) -> F32:
    """CLAHE on L of Lab, blended with the original by `amount` (0 = unchanged, 1 = full).

    The 256-bin histogram is built from an 8-bit L; the change it asks for is added to the
    dense float L, so smooth gradients stay smooth.
    """
    if amount <= 0:
        return bgr
    lightness = _lightness(bgr)
    levels = np.clip(np.rint(lightness * (255.0 / 100.0)), 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=CLIP_LIMIT, tileGridSize=TILE_GRID)
    change = clahe.apply(levels).astype(np.float32) - levels.astype(np.float32)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    lab[:, :, 0] = lightness
    unchanged = cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)
    lab[:, :, 0] = np.clip(lightness + np.float32(amount * 100.0 / 255.0) * change, 0.0, 100.0)
    # Only the difference is applied: the dense L differs slightly from OpenCV's own L, and
    # writing it back must not shift the image where CLAHE changes nothing.
    result = bgr + (cv2.cvtColor(lab, cv2.COLOR_Lab2BGR) - unchanged)
    return np.asarray(np.clip(result, 0.0, 1.0), dtype=np.float32)


class ClaheTool:
    name = "clahe"
    steps = frozenset({"local", "style"})
    accepts = frozenset({"tiff", "jpeg"})
    produces: str | None = None

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(options, {"amount"})
        if "amount" in options:
            value = options["amount"]
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or is_nan(value)
                or not 0 <= value <= 1
            ):
                errors.append("amount must be a number between 0 and 1")
        return errors

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        amount = float(ctx.options.get("amount", DEFAULT_AMOUNT))
        image = read_image(input_path)
        dtype = np.uint16 if image.dtype == np.uint16 else np.uint8
        result = from_float(apply_clahe(to_float(image), amount * STRENGTH_SCALE), dtype)
        return _write(input_path, out_dir, result, read_icc_profile(input_path))


def _write(input_path: Path, out_dir: Path, image: Image3, icc: bytes | None) -> Path:
    if kind_of(input_path) == "tiff":
        output = out_dir / f"{input_path.stem}.tif"
        write_tiff16(output, _as_u16(image), icc)
    else:
        output = out_dir / f"{input_path.stem}.jpg"
        write_jpeg(output, _as_u8(image), INTERMEDIATE_JPEG_QUALITY, icc=icc)
    return output


def _as_u16(image: Image3) -> Image3:
    if image.dtype == np.uint16:
        return image
    return (image.astype(np.uint16) * 257).astype(np.uint16)


def _as_u8(image: Image3) -> Image3:
    if image.dtype == np.uint8:
        return image
    return ((image.astype(np.uint32) + 128) // 257).astype(np.uint8)

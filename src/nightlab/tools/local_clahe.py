"""`clahe` tool: contrast-limited adaptive histogram equalisation on the Lab L channel."""

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from nightlab.kinds import kind_of
from nightlab.tools.base import ToolContext, check_unknown_options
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
TILE_GRID = (8, 8)
INTERMEDIATE_JPEG_QUALITY = 95


def apply_clahe(bgr: F32, amount: float) -> F32:
    """CLAHE on L of Lab, blended with the original by `amount` (0 = unchanged, 1 = full)."""
    if amount <= 0:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    lightness = np.clip(lab[:, :, 0] * (65535.0 / 100.0), 0, 65535).astype(np.uint16)
    clahe = cv2.createCLAHE(clipLimit=CLIP_LIMIT, tileGridSize=TILE_GRID)
    equalised = clahe.apply(lightness).astype(np.float32) * np.float32(100.0 / 65535.0)
    blended = lab[:, :, 0] * np.float32(1 - amount) + equalised * np.float32(amount)
    out = lab.copy()
    out[:, :, 0] = blended
    result = cv2.cvtColor(out, cv2.COLOR_Lab2BGR)
    return np.clip(result, 0.0, 1.0).astype(np.float32, copy=False)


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
                or math.isnan(value)
                or not 0 <= value <= 1
            ):
                errors.append("amount must be a number between 0 and 1")
        return errors

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        amount = float(ctx.options.get("amount", 0.5))
        image = read_image(input_path)
        dtype = np.uint16 if image.dtype == np.uint16 else np.uint8
        result = from_float(apply_clahe(to_float(image), amount), dtype)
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

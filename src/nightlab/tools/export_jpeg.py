"""`jpeg` export tool: optional unsharp mask, JPEG at a given quality, EXIF from the sources."""

import dataclasses
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from nightlab.tools.base import ToolContext, check_unknown_options
from nightlab.tools.exif import build_exif, read_metadata
from nightlab.tools.imageio import (
    F32,
    from_float,
    read_icc_profile,
    read_image,
    to_float,
    write_jpeg,
)

SHARPEN_SIGMA = 1.2


def unsharp(img: F32, amount: float) -> F32:
    """Unsharp mask with Gaussian sigma 1.2 and strength `amount`."""
    if amount <= 0:
        return img
    blurred = cv2.GaussianBlur(img, (0, 0), SHARPEN_SIGMA)
    sharpened: F32 = np.clip(img + np.float32(amount) * (img - blurred), 0.0, 1.0)
    return sharpened.astype(np.float32, copy=False)


class JpegExport:
    name = "jpeg"
    steps = frozenset({"export"})
    accepts = frozenset({"tiff", "jpeg"})
    produces: str | None = "jpeg"

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(options, {"quality", "sharpen", "gps"})
        if "gps" in options and options["gps"] not in ("keep", "strip"):
            errors.append('gps must be "keep" or "strip"')
        if "quality" in options:
            q = options["quality"]
            if isinstance(q, bool) or not isinstance(q, int) or not 1 <= q <= 100:
                errors.append("quality must be an integer between 1 and 100")
        if "sharpen" in options:
            s = options["sharpen"]
            if (
                isinstance(s, bool)
                or not isinstance(s, int | float)
                or math.isnan(s)
                or not 0 <= s <= 2
            ):
                errors.append("sharpen must be a number between 0 and 2")
        return errors

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        quality = int(ctx.options.get("quality", 92))
        sharpen = float(ctx.options.get("sharpen", 0.3))
        image = to_float(read_image(input_path))
        image8 = from_float(unsharp(image, sharpen), np.uint8)

        meta = read_metadata(ctx.source_files)
        if ctx.options.get("gps", "keep") == "strip":
            meta = dataclasses.replace(meta, gps=())
        exif = None
        if meta.is_empty:
            ctx.logger.warning(
                "%s: no metadata found in source files; JPEG written without EXIF", ctx.photo_id
            )
        else:
            exif = build_exif(meta)
        output = out_dir / f"{input_path.stem}.jpg"
        write_jpeg(output, image8, quality, exif, read_icc_profile(input_path))
        return output

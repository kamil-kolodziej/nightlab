"""Shared parts of the export tools: options, resizing, sharpening, EXIF and `exiftool`."""

import dataclasses
import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from nightlab.kinds import KIND_PRIORITY, kind_of
from nightlab.tools.base import PhotoError, ToolContext, check_unknown_options
from nightlab.tools.exif import build_exif, read_metadata
from nightlab.tools.external import run_program
from nightlab.tools.imageio import (
    F32,
    U8,
    from_float,
    read_icc_profile,
    read_image,
    to_float,
)

SHARPEN_SIGMA = 1.2
MIN_MAX_SIDE = 16
EXIFTOOL = "exiftool"
EXIFTOOL_TIMEOUT = 60.0
METADATA_MODES = ("basic", "exiftool")
COMMON_OPTIONS = {"quality", "sharpen", "gps", "max_side", "metadata"}


def unsharp(img: F32, amount: float) -> F32:
    """Unsharp mask with Gaussian sigma 1.2 and strength `amount`."""
    if amount <= 0:
        return img
    blurred = cv2.GaussianBlur(img, (0, 0), SHARPEN_SIGMA)
    sharpened: F32 = np.clip(img + np.float32(amount) * (img - blurred), 0.0, 1.0)
    return sharpened.astype(np.float32, copy=False)


def validate_options(options: dict[str, Any], extra: Collection[str] = ()) -> list[str]:
    """Errors in the options shared by all exports (`quality`, `sharpen`, `gps`, ...)."""
    errors = check_unknown_options(options, COMMON_OPTIONS | set(extra))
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
    if "max_side" in options:
        m = options["max_side"]
        if isinstance(m, bool) or not isinstance(m, int) or m < MIN_MAX_SIDE:
            errors.append(f"max_side must be a whole number of pixels, at least {MIN_MAX_SIDE}")
    if options.get("metadata", "basic") not in METADATA_MODES:
        errors.append('metadata must be "basic" or "exiftool"')
    return errors


def requirements_for(options: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """`exiftool` is needed only for `metadata = "exiftool"`."""
    return {"programs": (EXIFTOOL,)} if options.get("metadata") == "exiftool" else {}


def reduce_to(image: F32, max_side: int | None) -> F32:
    """Shrink so the long side is at most `max_side` (never enlarges)."""
    if max_side is None:
        return image
    height, width = image.shape[:2]
    long_side = max(height, width)
    if long_side <= max_side:
        return image
    scale = max_side / long_side
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized: F32 = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return resized


@dataclass
class Rendered:
    """An export-ready image with the metadata to embed."""

    image: U8
    exif: Image.Exif | None
    icc: bytes | None


def render(input_path: Path, ctx: ToolContext) -> Rendered:
    """Read, resize, sharpen and convert to 8 bit; build EXIF from the source files."""
    sharpen = float(ctx.options.get("sharpen", 0.3))
    max_side = ctx.options.get("max_side")
    image = reduce_to(to_float(read_image(input_path)), None if max_side is None else int(max_side))
    image8 = from_float(unsharp(image, sharpen), np.uint8)

    meta = read_metadata(ctx.source_files)
    if ctx.options.get("gps", "keep") == "strip":
        meta = dataclasses.replace(meta, gps=())
    exif = None
    if meta.is_empty:
        ctx.logger.warning(
            "%s: no metadata found in source files; written without EXIF", ctx.photo_id
        )
    else:
        exif = build_exif(meta)
    return Rendered(image8, exif, read_icc_profile(input_path))


def copy_metadata_with_exiftool(output: Path, ctx: ToolContext) -> None:
    """Copy all metadata of the best source file onto `output` with exiftool.

    Orientation is forced to 1 (the pixels are upright) and embedded previews are removed.
    Without a source file nothing is done.
    """
    sources = sorted(
        (p for p in ctx.source_files if kind_of(p) in KIND_PRIORITY),
        key=lambda p: KIND_PRIORITY.index(kind_of(p) or ""),
    )
    if not sources:
        ctx.logger.warning("%s: no source file to copy metadata from", ctx.photo_id)
        return
    with Image.open(output) as exported:
        width, height = exported.size
    command = [
        EXIFTOOL,
        "-overwrite_original",
        "-q",
        "-m",
        "-TagsFromFile",
        str(sources[0].absolute()),
        "-all:all",
        f"-ExifImageWidth={width}",  # the RAW's size must not leak into the export
        f"-ExifImageHeight={height}",
        "-Orientation#=1",
        "-PreviewImage=",
        "-ThumbnailImage=",
        "-JpgFromRaw=",
        "-OtherImage=",
        "-IFD1:all=",
    ]
    if ctx.options.get("gps", "keep") == "strip":
        command.append("-gps:all=")
    command += ["--", str(output.absolute())]
    result = run_program(command, EXIFTOOL_TIMEOUT)
    if result.returncode != 0:
        raise PhotoError(f"exiftool failed (exit code {result.returncode}): {result.error_text}")

"""Reading and writing for local edits: float images in, same kind and bit depth out."""

import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nightlab.kinds import kind_of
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

INTERMEDIATE_JPEG_QUALITY = 95


@dataclass(frozen=True)
class Edit:
    """An image to edit: sRGB-encoded BGR float32 in [0, 1], its source depth and profile."""

    image: F32
    dtype: type[np.uint8] | type[np.uint16]
    icc: bytes | None


def load_edit(path: Path) -> Edit:
    raw = read_image(path)
    dtype = np.uint16 if raw.dtype == np.uint16 else np.uint8
    return Edit(to_float(raw), dtype, read_icc_profile(path))


def _output_name(input_path: Path) -> str:
    return f"{input_path.stem}.{'tif' if kind_of(input_path) == 'tiff' else 'jpg'}"


def save_edit(input_path: Path, out_dir: Path, image: F32, edit: Edit) -> Path:
    """Write `image` into `out_dir` with the kind and bit depth of the input."""
    return save_array(input_path, out_dir, from_float(image, edit.dtype), edit.icc)


def save_array(input_path: Path, out_dir: Path, data: Image3, icc: bytes | None) -> Path:
    """Write an integer BGR array into `out_dir` as the kind of `input_path` (TIFF or JPEG)."""
    output = out_dir / _output_name(input_path)
    if kind_of(input_path) == "tiff":
        if data.dtype == np.uint8:
            data = (data.astype(np.uint16) * 257).astype(np.uint16)
        write_tiff16(output, data, icc)
    else:
        if data.dtype == np.uint16:
            data = ((data.astype(np.uint32) + 128) // 257).astype(np.uint8)
        write_jpeg(output, data, INTERMEDIATE_JPEG_QUALITY, icc=icc)
    return output


def save_unchanged(input_path: Path, out_dir: Path) -> Path:
    """Copy the input as it is (no re-encoding) when an edit finds nothing to do."""
    output = out_dir / _output_name(input_path)
    shutil.copyfile(input_path, output)
    return output

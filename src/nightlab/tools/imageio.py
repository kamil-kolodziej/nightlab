"""Image reading and writing helpers (OpenCV for TIFF, Pillow for JPEG).

Arrays are BGR (OpenCV convention), dtype uint8 or uint16.
"""

import io
import struct
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

from nightlab.kinds import kind_of

# Aliases document intent; numpy's dtype typing is too strict to be useful here.
U8 = NDArray[Any]
U16 = NDArray[Any]
F32 = NDArray[Any]
Image3 = NDArray[Any]


def read_image(path: Path) -> Image3:
    """Read a TIFF or JPEG as a BGR array. JPEG EXIF orientation is applied to the pixels."""
    kind = kind_of(path)
    if kind == "jpeg":
        with Image.open(path) as img:
            upright = ImageOps.exif_transpose(img).convert("RGB")
            rgb: Image3 = np.asarray(upright, dtype=np.uint8)
        return np.ascontiguousarray(rgb[:, :, ::-1])
    if kind == "tiff":
        data = np.fromfile(path, dtype=np.uint8)
        decoded = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if decoded is None:
            raise ValueError(f"cannot decode TIFF {path.name}")
        if decoded.ndim == 2:
            decoded = cv2.cvtColor(decoded, cv2.COLOR_GRAY2BGR)
        elif decoded.shape[2] == 4:
            decoded = decoded[:, :, :3]
        if decoded.dtype not in (np.uint8, np.uint16):
            raise ValueError(f"unsupported TIFF sample type {decoded.dtype} in {path.name}")
        return np.ascontiguousarray(decoded)
    raise ValueError(f"cannot read {path.name}: unsupported kind {kind!r}")


def to_float(img: Image3) -> F32:
    """Convert an integer image to float32 in [0, 1]."""
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    return (img.astype(np.float32) / np.float32(scale)).astype(np.float32, copy=False)


def from_float(img: F32, dtype: type[np.uint8] | type[np.uint16]) -> Image3:
    """Convert float [0, 1] to uint8/uint16 with rounding and clipping."""
    scale = 65535.0 if dtype is np.uint16 else 255.0
    return np.clip(np.rint(img * np.float32(scale)), 0, scale).astype(dtype)


ICC_TAG = 34675
_TYPE_UNDEFINED = 7


def write_tiff16(path: Path, bgr16: U16, icc: bytes | None = None) -> None:
    """Write a 16-bit BGR array as TIFF, optionally embedding an ICC profile."""
    ok, buf = cv2.imencode(".tif", bgr16)
    if not ok:
        raise ValueError(f"cannot encode TIFF {path.name}")
    data = buf.tobytes()
    if icc:
        data = _embed_icc(data, icc)
    path.write_bytes(data)


def _embed_icc(data: bytes, icc: bytes) -> bytes:
    """Add (or replace) the ICC profile tag of the first IFD of a classic TIFF."""
    endian = "<" if data[:2] == b"II" else ">"
    (ifd_offset,) = struct.unpack_from(endian + "I", data, 4)
    (count,) = struct.unpack_from(endian + "H", data, ifd_offset)
    entries = [
        data[ifd_offset + 2 + 12 * i : ifd_offset + 14 + 12 * i]
        for i in range(count)
        if struct.unpack_from(endian + "H", data, ifd_offset + 2 + 12 * i)[0] != ICC_TAG
    ]
    next_ifd = data[ifd_offset + 2 + 12 * count : ifd_offset + 6 + 12 * count]
    out = bytearray(data)
    if len(out) % 2:
        out.append(0)
    icc_offset = len(out)
    out += icc
    if len(out) % 2:
        out.append(0)
    entries.append(struct.pack(endian + "HHII", ICC_TAG, _TYPE_UNDEFINED, len(icc), icc_offset))
    entries.sort(key=lambda e: struct.unpack_from(endian + "H", e)[0])
    new_ifd_offset = len(out)
    out += struct.pack(endian + "H", len(entries)) + b"".join(entries) + next_ifd
    struct.pack_into(endian + "I", out, 4, new_ifd_offset)
    return bytes(out)


def read_icc_profile(path: Path) -> bytes | None:
    """Embedded ICC profile of a JPEG or TIFF file, or None."""
    try:
        kind = kind_of(path)
        if kind == "jpeg":
            with Image.open(path) as img:
                profile = img.info.get("icc_profile")
            return bytes(profile) if profile else None
        if kind == "tiff":
            return _read_tiff_icc(path)
    except (OSError, struct.error, ValueError):
        return None
    return None


def _read_tiff_icc(path: Path) -> bytes | None:
    with path.open("rb") as fh:
        header = fh.read(8)
        if header[:2] not in (b"II", b"MM"):
            return None
        endian = "<" if header[:2] == b"II" else ">"
        (ifd_offset,) = struct.unpack(endian + "I", header[4:8])
        fh.seek(ifd_offset)
        (count,) = struct.unpack(endian + "H", fh.read(2))
        for _ in range(count):
            tag, _typ, length, offset = struct.unpack(endian + "HHII", fh.read(12))
            if tag == ICC_TAG:
                fh.seek(offset)
                return fh.read(length)
    return None


def write_jpeg(
    path: Path,
    bgr8: U8,
    quality: int,
    exif: Image.Exif | None = None,
    icc: bytes | None = None,
) -> None:
    rgb = np.ascontiguousarray(bgr8[:, :, ::-1])
    buffer = io.BytesIO()
    # No `optimize=True`: Pillow raises "broken data stream" for large noisy images with it.
    kwargs: dict[str, object] = {"quality": quality}
    if quality >= 90:
        kwargs["subsampling"] = 0
    if exif is not None:
        kwargs["exif"] = exif
    if icc:
        kwargs["icc_profile"] = icc
    Image.fromarray(rgb, "RGB").save(buffer, format="JPEG", **kwargs)
    path.write_bytes(buffer.getvalue())

"""Image reading and writing helpers (OpenCV for TIFF, Pillow for JPEG).

Arrays are BGR (OpenCV convention), dtype uint8 or uint16.
"""

import io
import struct
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

from nightlab.kinds import kind_of
from nightlab.limits import MAX_PIXELS
from nightlab.tools.base import CorruptOutputError, PhotoError

# Aliases document intent; numpy's dtype typing is too strict to be useful here.
U8 = NDArray[Any]
U16 = NDArray[Any]
F32 = NDArray[Any]
Image3 = NDArray[Any]


def check_pixels(width: int, height: int, what: str = "image") -> None:
    """Raise a PhotoError if an image of this size exceeds `MAX_PIXELS`."""
    if width * height > MAX_PIXELS:
        raise PhotoError(
            f"{what} too large: {width}x{height} = {width * height / 1e6:.0f} MP "
            f"(limit {MAX_PIXELS / 1e6:.0f} MP)"
        )


@contextmanager
def open_checked(source: Any, what: str = "image") -> Iterator[Image.Image]:
    """`Image.open` that refuses oversized images and turns Pillow's decompression-bomb
    warnings into errors. The size is checked before any pixel is decoded."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            img = Image.open(source)
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise PhotoError(f"{what} too large (decompression bomb guard): {exc}") from exc
    with img:
        check_pixels(img.width, img.height, what)
        yield img


_TIFF_TYPE_SIZE = {3: 2, 4: 4, 16: 8}


def tiff_dimensions(path: Path) -> tuple[int, int]:
    """Width and height from the first IFD of a TIFF or BigTIFF, without decoding it.

    Also refuses sample sizes wider than 16 bit (their decoded arrays would be huge).
    """
    width, height, _ = _tiff_header(path)
    return width, height


def _tiff_header(path: Path) -> tuple[int, int, int]:
    """Width, height and ExtraSamples (tag 338, 0 when absent) of the first IFD."""
    try:
        with path.open("rb") as fh:
            head = fh.read(16)
            endian = "<" if head[:2] == b"II" else ">" if head[:2] == b"MM" else ""
            if not endian:
                raise PhotoError(f"{path.name}: not a TIFF file")
            (magic,) = struct.unpack(endian + "H", head[2:4])
            big = magic == 43
            if big:
                (ifd_offset,) = struct.unpack(endian + "Q", head[8:16])
                count_fmt, count_size, entry_size, inline = "Q", 8, 20, 8
            else:
                (ifd_offset,) = struct.unpack(endian + "I", head[4:8])
                count_fmt, count_size, entry_size, inline = "H", 2, 12, 4
            fh.seek(ifd_offset)
            (count,) = struct.unpack(endian + count_fmt, fh.read(count_size))
            if count > 512:
                raise PhotoError(f"{path.name}: unreadable TIFF header (too many tags)")
            found: dict[int, int] = {}
            bits: list[int] = []
            previous = -1
            for _ in range(count):
                entry = fh.read(entry_size)
                tag, kind = struct.unpack(endian + "HH", entry[:4])
                # libtiff and OpenCV take the first of two equal tags and expect ascending
                # order; a reader that kept the last would see other dimensions than they do
                if tag == previous:
                    raise PhotoError(f"{path.name}: TIFF header with a duplicate tag ({tag})")
                if tag < previous:
                    raise PhotoError(f"{path.name}: TIFF header with tags out of order")
                previous = tag
                if tag not in (256, 257, 258, 277, 338):
                    continue
                fmt = {3: "H", 4: "I", 16: "Q"}.get(kind)
                if not fmt:
                    continue
                size = struct.calcsize(fmt)
                (items,) = struct.unpack(
                    endian + ("Q" if big else "I"), entry[4 : 4 + (8 if big else 4)]
                )
                value_at = 12 if big else 8
                if tag == 338 and items > 1 and items * size > inline:
                    continue  # a list stored elsewhere: the field is an offset; treat as straight
                if tag in (256, 257, 277, 338):
                    (found[tag],) = struct.unpack(endian + fmt, entry[value_at : value_at + size])
                    continue
                if items > 16:
                    raise PhotoError(f"{path.name}: unreadable TIFF sample description")
                if items * size <= inline:
                    raw = entry[value_at : value_at + items * size]
                else:
                    (where,) = struct.unpack(
                        endian + ("Q" if big else "I"), entry[value_at : value_at + inline]
                    )
                    here = fh.tell()
                    fh.seek(where)
                    raw = fh.read(items * size)
                    fh.seek(here)
                bits = list(struct.unpack(endian + fmt * items, raw))
            if bits and max(bits) > 16:
                raise PhotoError(
                    f"{path.name}: {max(bits)}-bit TIFF samples are not supported "
                    "(only 8 and 16 bit)"
                )
            samples = found.get(277, 1)
            if samples not in (1, 3, 4):
                raise PhotoError(f"{path.name}: {samples} samples per pixel are not supported")
            width, height = found[256], found[257]
    except (OSError, struct.error, KeyError) as exc:
        raise PhotoError(f"{path.name}: cannot read the TIFF header ({exc})") from exc
    _cross_check(path, width, height)
    return width, height, found.get(338, 0)


def _cross_check(path: Path, width: int, height: int) -> None:
    """Compare the header read above with Pillow's own header-only read, where Pillow can
    open the file (it cannot open every 16-bit colour TIFF; then there is nothing to compare)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Image.open(path) as img:
                size = tuple(img.size)
    except Exception:
        return
    if size != (width, height):
        raise PhotoError(
            f"{path.name}: the TIFF header and Pillow disagree about the size "
            f"({width}x{height} against {size[0]}x{size[1]})"
        )


def read_image(path: Path) -> Image3:
    """Read a TIFF or JPEG as a BGR array. JPEG EXIF orientation is applied to the pixels.

    Images larger than `MAX_PIXELS` raise a `PhotoError` before they are decoded.
    """
    kind = kind_of(path)
    if kind == "jpeg":
        with open_checked(path, path.name) as img:
            upright = ImageOps.exif_transpose(img).convert("RGB")
            rgb: Image3 = np.asarray(upright, dtype=np.uint8)
        return np.ascontiguousarray(rgb[:, :, ::-1])
    if kind == "tiff":
        width, height, extra = _tiff_header(path)
        check_pixels(width, height, what=path.name)
        data = np.fromfile(path, dtype=np.uint8)
        decoded = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if decoded is None:
            raise ValueError(f"cannot decode TIFF {path.name}")
        if decoded.ndim == 2:
            decoded = cv2.cvtColor(decoded, cv2.COLOR_GRAY2BGR)
        if decoded.dtype not in (np.uint8, np.uint16):
            raise ValueError(f"unsupported TIFF sample type {decoded.dtype} in {path.name}")
        if decoded.ndim == 3 and decoded.shape[2] == 4:
            # libtiff's RGBA reader premultiplies 8-bit colour for ExtraSamples 1 and 2; 16-bit
            # samples arrive as stored, so only "associated" (1) is premultiplied there.
            premultiplied = extra in (1, 2) if decoded.dtype == np.uint8 else extra == 1
            decoded = _composite_on_white(decoded, premultiplied)
        return np.ascontiguousarray(decoded)
    raise ValueError(f"cannot read {path.name}: unsupported kind {kind!r}")


def _composite_on_white(bgra: Image3, premultiplied: bool) -> Image3:
    """Drop the alpha channel of a BGRA image by compositing it on white."""
    top = np.float32(np.iinfo(bgra.dtype).max)
    alpha = bgra[:, :, 3:4].astype(np.float32)
    alpha /= top
    out = bgra[:, :, :3].astype(np.float32)
    if premultiplied:  # colour already carries the alpha: add the white that shows through
        alpha -= 1
        alpha *= -top  # top * (1 - alpha)
        out += alpha
    else:
        out -= top
        out *= alpha
        out += top
    np.rint(out, out=out)
    np.clip(out, 0, top, out=out)  # invalid premultiplied data (colour above alpha)
    return out.astype(bgra.dtype)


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

#: TIFF compression tag values; `none` is code 1.
_TIFF_CODES = {"deflate": 8, "lzw": 5, "none": 1}
_PREDICTOR_HORIZONTAL = 2
_tiff_compression = "deflate"


@contextmanager
def use_tiff_compression(mode: str) -> Iterator[None]:
    """Write the TIFFs of the block with `mode` (`deflate`, `lzw` or `none`); the previous
    mode is restored afterwards. Compression is lossless."""
    global _tiff_compression
    if mode not in _TIFF_CODES:
        raise ValueError(f"unknown TIFF compression {mode!r} (use {', '.join(_TIFF_CODES)})")
    previous, _tiff_compression = _tiff_compression, mode
    try:
        yield
    finally:
        _tiff_compression = previous


def write_tiff16(path: Path, bgr16: U16, icc: bytes | None = None) -> None:
    """Write a 16-bit BGR array as a (by default Deflate-compressed) TIFF, optionally
    embedding an ICC profile. The file is read back once; one that does not decode raises
    `CorruptOutputError`."""
    check_pixels(bgr16.shape[1], bgr16.shape[0], path.name)  # so the read-back cannot trip on it
    code = _TIFF_CODES[_tiff_compression]
    params = [cv2.IMWRITE_TIFF_COMPRESSION, code]
    if code != 1:
        params += [cv2.IMWRITE_TIFF_PREDICTOR, _PREDICTOR_HORIZONTAL]
    ok, buf = cv2.imencode(".tif", bgr16, params)
    if not ok:
        raise ValueError(f"cannot encode TIFF {path.name}")
    data = buf.tobytes()
    if icc:
        data = _embed_icc(data, icc)
    path.write_bytes(data)
    del buf, data  # the read-back decodes the whole image again: do not hold the encoded copy
    try:
        read_image(path)
    except MemoryError:
        raise  # not a damaged file: no retry
    except Exception as exc:
        raise CorruptOutputError(f"{path.name}: the TIFF just written does not read back") from exc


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
                if offset + length > fh.seek(0, io.SEEK_END):
                    return None  # a corrupt tag: no huge read and no stray bytes as a profile
                fh.seek(offset)
                profile = fh.read(length)
                return profile if profile[36:40] == b"acsp" else None  # not an ICC profile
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

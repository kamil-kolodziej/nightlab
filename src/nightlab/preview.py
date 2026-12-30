"""Preview loading for judges: a small, upright, 8-bit BGR image of a photo."""

import io
import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO

import cv2
import numpy as np
import rawpy
from numpy.typing import NDArray
from PIL import ExifTags, ImageOps

from nightlab.kinds import kind_of
from nightlab.tools.base import JudgeInput, PhotoError
from nightlab.tools.imageio import check_pixels, open_checked, read_image

log = logging.getLogger(__name__)

Bgr8 = NDArray[Any]


@dataclass
class _Loaded:
    image: Bgr8  # reduced to at most `max_side`, 8-bit BGR, upright
    source_side: int  # long side of the source before reduction
    oriented: bool = False  # the source said itself which way up it is
    flip: int = 0  # how the RAW says the camera was turned (LibRaw's `sizes.flip`)


@dataclass(frozen=True)
class CameraView:
    """What the camera shows of a photo, and which of its files it was read from."""

    image: Bgr8  # upright, 8-bit BGR
    path: Path
    source: str  # the file's kind, or "raw preview" / "raw decode"


#: LibRaw's `flip` values, for an embedded preview that does not say its own orientation
_TURNS = {3: cv2.ROTATE_180, 5: cv2.ROTATE_90_COUNTERCLOCKWISE, 6: cv2.ROTATE_90_CLOCKWISE}


def load_camera_view(files: Mapping[str, Path], max_side: int) -> CameraView:
    """The photo in `files` (kind -> path) as the camera shows it, long side at most `max_side`.

    The first kind there is, of: JPEG, TIFF, WebP, AVIF, RAW. Of a RAW the embedded preview,
    whatever its size; a half-size decode if it has none. Only a regular file is opened.
    """
    kind = next(kind for kind in ("jpeg", "tiff", "webp", "avif", "raw") if kind in files)
    path = files[kind]
    if not path.is_file():
        problem = "is not a regular file" if path.exists() else "is missing"
        raise PhotoError(f"{path.name} {problem}")
    if kind != "raw":
        return CameraView(_file_loader(path, max_side)().image, path, kind)
    try:
        preview = _raw_thumbnail(path, max_side)
    except Exception as exc:  # a damaged preview is no preview
        log.debug("RAW preview of %s failed: %s", path.name, exc)
        preview = None
    if preview is None:
        return CameraView(_raw_half_size(path, max_side).image, path, "raw decode")
    image = preview.image
    # a portrait preview has been turned by the camera already
    if not preview.oriented and preview.flip in _TURNS and image.shape[1] > image.shape[0]:
        image = cv2.rotate(image, _TURNS[preview.flip])
    return CameraView(image, path, "raw preview")


def load_preview(photo: JudgeInput, max_side: int = 1500) -> Bgr8:
    """A BGR uint8 preview of `photo`, upright, with its long side at most `max_side`.

    Sources, in order: a camera JPEG among the source files; the working file if it is a
    JPEG or TIFF; the RAW's embedded thumbnail; a half-size RAW decode. A source is used
    only if its own long side is at least `max_side`, so that sharpness is always measured
    at the same scale; if no source is that large, the largest one is used. EXIF
    orientation is applied. Images are only ever reduced, never enlarged.
    """
    attempts: list[tuple[str, Callable[[], _Loaded | None]]] = []
    for path in photo.source_files:
        if kind_of(path) == "jpeg":
            attempts.append((f"camera JPEG {path.name}", _file_loader(path, max_side)))
    if kind_of(photo.working_file) in ("jpeg", "tiff"):
        attempts.append(
            (f"working file {photo.working_file.name}", _file_loader(photo.working_file, max_side))
        )
    raw_files = [p for p in (photo.working_file, *photo.source_files) if kind_of(p) == "raw"]
    if raw_files:
        raw = raw_files[0]
        attempts.append((f"RAW thumbnail {raw.name}", lambda: _raw_thumbnail(raw, max_side)))
        attempts.append((f"RAW decode {raw.name}", lambda: _raw_half_size(raw, max_side)))

    best: _Loaded | None = None
    problems: list[str] = []
    for label, load in attempts:
        try:
            loaded = load()
        except Exception as exc:
            problems.append(f"{label}: {exc}")
            log.debug("preview of %s: %s failed: %s", photo.stem, label, exc)
            continue
        if loaded is None:
            continue
        if loaded.source_side >= max_side:
            return loaded.image
        if best is None or loaded.source_side > best.source_side:
            best = loaded
    if best is not None:
        return best.image
    raise PhotoError(f"cannot load a preview of {photo.stem} ({'; '.join(problems) or 'no image'})")


def _file_loader(path: Path, max_side: int) -> Callable[[], _Loaded | None]:
    def load() -> _Loaded:
        if kind_of(path) == "tiff":
            image = read_image(path)
            side = max(image.shape[:2])
            return _Loaded(_to_8bit(_limit(image, max_side)), side)
        with path.open("rb") as handle:
            return _decode_jpeg(handle, max_side)

    return load


def _limit(image: Bgr8, max_side: int) -> Bgr8:
    """Reduce so the long side is at most `max_side` (any dtype); never enlarges."""
    height, width = image.shape[:2]
    long_side = max(height, width)
    if long_side <= max_side:
        return image
    scale = max_side / long_side
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized: Bgr8 = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return resized


def _to_8bit(image: Bgr8) -> Bgr8:
    """16-bit to 8-bit with integer rounding (no float copies)."""
    if image.dtype == np.uint16:
        return ((image.astype(np.uint32) + 128) // 257).astype(np.uint8)
    return image


def _decode_jpeg(source: BinaryIO, max_side: int) -> _Loaded:
    with open_checked(source, "image") as img:
        width, height = img.size
        side = max(width, height)
        scale = max_side / side
        if scale < 1:  # let the decoder skip detail we would discard anyway
            img.draft("RGB", (math.ceil(width * scale), math.ceil(height * scale)))
        oriented = img.getexif().get(ExifTags.Base.Orientation, 1) != 1
        upright = ImageOps.exif_transpose(img).convert("RGB")
        rgb = np.asarray(upright, dtype=np.uint8)
    image = np.ascontiguousarray(rgb[:, :, ::-1])
    return _Loaded(_limit(image, max_side), side, oriented)


def _raw_thumbnail(path: Path, max_side: int) -> _Loaded | None:
    """The embedded thumbnail, or None if the file has no usable one."""
    with rawpy.imread(str(path)) as raw:
        flip = getattr(getattr(raw, "sizes", None), "flip", 0)
        try:
            thumb = raw.extract_thumb()
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
            return None
    try:
        if thumb.format == rawpy.ThumbFormat.JPEG:
            return replace(_decode_jpeg(io.BytesIO(thumb.data), max_side), flip=flip)
        if thumb.format == rawpy.ThumbFormat.BITMAP:
            bitmap = np.asarray(thumb.data, dtype=np.uint8)
            if bitmap.ndim == 2:
                bitmap = bitmap[:, :, None]
            if bitmap.shape[2] == 1:  # a grey thumbnail (some monochrome or old RAWs)
                image = np.ascontiguousarray(np.repeat(bitmap, 3, axis=2))
            elif bitmap.shape[2] == 3:
                image = np.ascontiguousarray(bitmap[:, :, ::-1])
            else:
                return None
            return _Loaded(_limit(image, max_side), max(image.shape[:2]), flip=flip)
    except (OSError, ValueError):
        return None
    return None


def _raw_half_size(path: Path, max_side: int) -> _Loaded:
    with rawpy.imread(str(path)) as raw:
        sizes = getattr(raw, "sizes", None)
        if sizes is not None:
            check_pixels(sizes.raw_width, sizes.raw_height, path.name)
        rgb = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
    image = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[:, :, ::-1])
    return _Loaded(_limit(image, max_side), max(image.shape[:2]))

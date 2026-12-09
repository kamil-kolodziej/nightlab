"""Images for the model: small upright JPEG previews."""

from pathlib import Path
from typing import Any

import cv2
from numpy.typing import NDArray

from nightlab.kinds import kind_of
from nightlab.preview import load_preview
from nightlab.tools.base import JudgeInput

JPEG_QUALITY = 90


def encode_jpeg(bgr: NDArray[Any], quality: int = JPEG_QUALITY) -> bytes:
    """A BGR uint8 image as JPEG bytes (deterministic for the same pixels)."""
    ok, buffer = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("cannot encode the preview as JPEG")
    return bytes(buffer.tobytes())


def photo_preview(photo: JudgeInput, side: int) -> bytes:
    """A JPEG preview of a photo as a judge sees it (camera JPEG, thumbnail or decode)."""
    return encode_jpeg(load_preview(photo, max_side=side))


def file_preview(path: Path, side: int, stem: str = "") -> bytes:
    """A JPEG preview of exactly this file (a processing tool's current working file)."""
    photo = JudgeInput(stem or path.stem, path, kind_of(path) or "", (), {})
    return photo_preview(photo, side)

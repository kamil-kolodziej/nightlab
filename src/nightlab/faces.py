"""Face detection service (YuNet through OpenCV's `FaceDetectorYN`), shared by several tools.

Results are cached per image content for the lifetime of the process, so judges and
processing tools that look at the same pixels detect faces only once.
"""

import hashlib
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from nightlab.models import ModelError, require_model

MODEL_NAME = "yunet"
#: Larger images are reduced to this long side before detection.
MAX_DETECT_SIDE = 1024
CACHE_SIZE = 16
DEFAULT_THRESHOLD = 0.7

Bgr8 = NDArray[Any]


@dataclass(frozen=True)
class Face:
    """A detected face in pixel coordinates of the analysed image.

    `landmarks` are the five YuNet points: the subject's right eye, left eye (the right
    eye appears on the left of the picture), nose tip and the two mouth corners.
    """

    x: float
    y: float
    w: float
    h: float
    confidence: float
    landmarks: tuple[tuple[float, float], ...]

    @property
    def area(self) -> float:
        return self.w * self.h

    def scaled(self, factor: float) -> "Face":
        """The same face in an image `factor` times larger."""
        return replace(
            self,
            x=self.x * factor,
            y=self.y * factor,
            w=self.w * factor,
            h=self.h * factor,
            landmarks=tuple((px * factor, py * factor) for px, py in self.landmarks),
        )


@dataclass(frozen=True)
class FaceFilter:
    """Which detected faces are big enough to judge or edit.

    `min_fraction` is the least width of the face as a fraction of the image width,
    `min_side` the least length (in pixels) of the shorter side of its box. Zero disables a
    criterion.
    """

    min_fraction: float = 0.0
    min_side: float = 0.0

    def accepts(self, face: Face, shape: tuple[int, ...]) -> bool:
        """Is `face` (in pixels of an image of `shape`, height first) big enough?"""
        return face.w >= self.min_fraction * shape[1] and min(face.w, face.h) >= self.min_side


#: Presets: the skin-colour guard and `face_light` judge the same faces.
SKIN_AND_LIGHT = FaceFilter(min_fraction=0.03)
SHARPNESS = FaceFilter(min_side=48)
EYES = FaceFilter(min_side=40)


def usable(found: list[Face], shape: tuple[int, ...], rule: FaceFilter) -> list[Face]:
    """The faces of `found` that `rule` accepts, in the same order."""
    return [face for face in found if rule.accepts(face, shape)]


_detector: Any = None
_detector_threshold = DEFAULT_THRESHOLD
_cache: "OrderedDict[tuple[str, float], tuple[Face, ...]]" = OrderedDict()


def _create_detector(path: Path, threshold: float) -> Any:
    return cv2.FaceDetectorYN.create(str(path), "", (320, 320), threshold, 0.3, 5000)


def available() -> bool:
    """True if the face model is downloaded (the service can be used without a download)."""
    try:
        require_model(MODEL_NAME)
    except ModelError:
        return False
    return True


def clear_cache() -> None:
    """Forget cached detections and the loaded detector (used by tests)."""
    global _detector
    _detector = None
    _cache.clear()


def _reduced(image: Bgr8) -> tuple[Bgr8, float]:
    """The image as uint8, reduced to `MAX_DETECT_SIDE`, and the factor it was reduced by."""
    height, width = image.shape[:2]
    factor = max(1.0, max(height, width) / MAX_DETECT_SIDE)
    small = image
    if factor > 1.0:
        size = (max(1, round(width / factor)), max(1, round(height / factor)))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    if small.dtype != np.uint8:  # float images in [0, 1]
        small = np.clip(np.rint(small * 255.0), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(small), factor


def detect(image: Bgr8, threshold: float = DEFAULT_THRESHOLD) -> list[Face]:
    """Faces of a BGR image (uint8, or float in [0, 1]), largest first.

    Boxes are in pixels of the given image. Large images are reduced first (so only the small
    copy is hashed and analysed). Raises `ModelError` without the model.
    """
    small, factor = _reduced(image)
    digest = hashlib.blake2b(small.tobytes(), digest_size=16)
    digest.update(f"{small.shape}{factor:.6f}".encode())
    key = (digest.hexdigest(), threshold)
    cached = _cache.get(key)
    if cached is not None:
        _cache.move_to_end(key)
        return list(cached)
    found = [face.scaled(factor) for face in _detect_small(small, threshold)]
    found.sort(key=lambda face: -face.area)
    _cache[key] = tuple(found)
    while len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)
    return found


def _detect_small(small: Bgr8, threshold: float) -> list[Face]:
    global _detector, _detector_threshold
    path = require_model(MODEL_NAME)
    if _detector is None or _detector_threshold != threshold:
        _detector = _create_detector(path, threshold)
        _detector_threshold = threshold
    _detector.setInputSize((small.shape[1], small.shape[0]))
    _, rows = _detector.detect(small)
    if rows is None:
        return []
    return [_face_from_row(row) for row in rows]


def _face_from_row(row: Any) -> Face:
    values = [float(v) for v in row]
    landmarks = tuple((values[i], values[i + 1]) for i in range(4, 14, 2))
    return Face(values[0], values[1], values[2], values[3], values[14], landmarks)

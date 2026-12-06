"""Guided filter (He et al.) with a single-channel guide: edge-aware smoothing of a mask."""

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

F32 = NDArray[Any]


def _box(image: F32, radius: int) -> F32:
    size = 2 * radius + 1
    result: F32 = cv2.boxFilter(image, cv2.CV_32F, (size, size), borderType=cv2.BORDER_REPLICATE)
    return result


def guided_filter(guide: F32, source: F32, radius: int, eps: float) -> F32:
    """Smooth `source` while following the edges of `guide` (both 2-D float32, same shape).

    `radius` is the window radius in pixels, `eps` the regularisation (larger = smoother).
    """
    mean_guide = _box(guide, radius)
    mean_source = _box(source, radius)
    covariance = _box(guide * source, radius) - mean_guide * mean_source
    variance = _box(guide * guide, radius) - mean_guide * mean_guide
    slope = covariance / (variance + np.float32(eps))
    offset = mean_source - slope * mean_guide
    result = _box(slope, radius) * guide + _box(offset, radius)
    return np.asarray(result, dtype=np.float32)

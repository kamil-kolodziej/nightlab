"""Guided filter (He et al.) with a single-channel guide: edge-aware smoothing of a mask."""

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

F32 = NDArray[Any]


def box_filter(image: F32, radius: int) -> F32:
    """Mean over a (2 `radius` + 1)² window; the edge pixels are repeated outwards."""
    size = 2 * radius + 1
    result: F32 = cv2.boxFilter(image, cv2.CV_32F, (size, size), borderType=cv2.BORDER_REPLICATE)
    return result


def guided_coefficients(guide: F32, source: F32, radius: int, eps: float) -> tuple[F32, F32]:
    """The averaged linear coefficients (slope, offset) of the guided filter, whose result is
    `slope * guide + offset`. They vary slowly, so they can also be scaled up and applied to the
    guide at a larger size. Arguments as for `guided_filter`.
    """
    mean_guide = box_filter(guide, radius)
    mean_source = box_filter(source, radius)
    covariance = box_filter(guide * source, radius) - mean_guide * mean_source
    variance = box_filter(guide * guide, radius) - mean_guide * mean_guide
    slope = covariance / (variance + np.float32(eps))
    offset = mean_source - slope * mean_guide
    return box_filter(slope, radius), box_filter(offset, radius)


def guided_filter(guide: F32, source: F32, radius: int, eps: float) -> F32:
    """Smooth `source` while following the edges of `guide` (both 2-D float32, same shape).

    `radius` is the window radius in pixels, `eps` the regularisation (larger = smoother).
    """
    slope, offset = guided_coefficients(guide, source, radius, eps)
    return np.asarray(slope * guide + offset, dtype=np.float32)

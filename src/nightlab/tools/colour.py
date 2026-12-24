"""Pure colour maths shared by the tools: Rec.709 luma, sRGB transfer curve, saturation."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[Any]

__all__ = [
    "LUMA_BGR",
    "LUMA_RGB",
    "luminance",
    "saturate",
    "srgb_decode",
    "srgb_encode",
]

#: Rec.709 luma weights, one definition in both channel orders.
LUMA_RGB = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
LUMA_BGR = LUMA_RGB[::-1].copy()


def luminance(bgr: F32) -> F32:
    """Rec.709 luminance of a BGR float image."""
    return np.asarray(bgr @ LUMA_BGR, dtype=np.float32)


def srgb_encode(lin: F32) -> F32:
    """Linear [0, 1] to sRGB-encoded [0, 1]."""
    lin = np.clip(lin, 0.0, 1.0)
    encoded = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return encoded.astype(np.float32, copy=False)


def srgb_decode(encoded: F32) -> F32:
    """sRGB-encoded [0, 1] to linear [0, 1]."""
    value = np.clip(encoded, 0.0, 1.0)
    linear = np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
    return linear.astype(np.float32, copy=False)


def saturate(bgr: F32, factor: float) -> F32:
    """Scale chroma around luminance by `factor`."""
    y = luminance(bgr)[..., None]
    return np.clip(y + np.float32(factor) * (bgr - y), 0.0, 1.0).astype(np.float32, copy=False)

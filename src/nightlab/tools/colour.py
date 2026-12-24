"""Pure colour maths shared by the tools: Rec.709 luma, sRGB transfer curve, saturation, OkLab.

Channel order: the image helpers `luminance` and `saturate` take BGR (OpenCV order);
`to_oklab`, `from_oklab` and `LUMA_RGB` work on RGB.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[Any]

__all__ = [
    "F32",
    "LUMA_BGR",
    "LUMA_RGB",
    "from_oklab",
    "luminance",
    "saturate",
    "srgb_decode",
    "srgb_encode",
    "to_oklab",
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
    """Simple luminance mix: scale each channel's distance from luminance by `factor`, clipped
    to [0, 1]. The OkLCh chroma scaling used by the edits is in `adjust`."""
    y = luminance(bgr)[..., None]
    return np.clip(y + np.float32(factor) * (bgr - y), 0.0, 1.0).astype(np.float32, copy=False)


# Ottosson's OkLab matrices (linear sRGB <-> LMS <-> Lab)
_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)
_M1_INV = np.linalg.inv(_M1).astype(np.float32)
_M2_INV = np.linalg.inv(_M2).astype(np.float32)
_M1_F = _M1.astype(np.float32)
_M2_F = _M2.astype(np.float32)


def to_oklab(lin: F32) -> F32:
    """Linear sRGB (RGB order) to OkLab (L, a, b)."""
    lms = np.cbrt(lin @ _M1_F.T)
    return np.asarray(lms @ _M2_F.T, dtype=np.float32)


def from_oklab(lab: F32) -> F32:
    """OkLab (L, a, b) to linear sRGB (RGB order)."""
    lms = lab @ _M2_INV.T
    return np.asarray((lms * lms * lms) @ _M1_INV.T, dtype=np.float32)

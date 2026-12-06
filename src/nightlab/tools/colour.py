"""Colour helpers for edits in linear light."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from nightlab.tools.develop_basic import luminance, srgb_encode

F32 = NDArray[Any]

__all__ = ["luminance", "srgb_decode", "srgb_encode"]


def srgb_decode(encoded: F32) -> F32:
    """sRGB-encoded [0, 1] to linear [0, 1]."""
    value = np.clip(encoded, 0.0, 1.0)
    linear = np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
    return linear.astype(np.float32, copy=False)

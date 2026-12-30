"""Highlight recovery of `basic`: bright objects keep their structure through the tone curve.

A large exposure gain pushes a bright object in a darker scene into the flat shoulder of the
curve. Here, before the curve, the detail of bright pixels around their local level (the "base",
an edge-aware blur of the luminance) is amplified, and where a bright area is textured its base
is lowered towards a knee. A smooth bright area has nothing to recover and would only turn flat,
so it is not lowered. All of it works in EV (log2 of scene-linear luminance).

The base of each pixel follows its own luminance (the guided filter's averaged coefficients,
applied at full size), so a dark detail in front of a bright surround stays dark. The
coefficients and the texture measure come from a reduced copy.
"""

import math

import cv2
import numpy as np

from nightlab.tools.colour import F32, luminance
from nightlab.tools.guided import box_filter, guided_coefficients

#: Long side of the reduced copy the maps are computed on.
WORK_SIDE = 1024
#: Where the area is textured, a base brighter than this (scene-linear) is lowered towards it;
#: also, only pixels brighter than it count for the texture.
KNEE = 0.5
#: Half width (EV) of the soft start around the knee.
SOFT_EV = 0.5
#: Window radius of the base (guided filter), as a share of the long side.
BASE_RADIUS = 0.02
#: Regularisation of the guided filter (EV²): the base follows edges with a larger variance.
BASE_EPS = 0.5
#: Window radius of the texture measure, as a share of the long side. Small, so that fine
#: structure (glitter, print) counts and broad shading (the folds of a cloud) counts less.
TEXTURE_RADIUS = 0.003
#: Texture is the standard deviation (EV) of the detail among the bright pixels: nothing is
#: lowered up to `TEXTURE_NONE`, the lowering is full from `TEXTURE_FULL`.
TEXTURE_NONE = 0.05
TEXTURE_FULL = 0.09
#: A window with a smaller share of bright pixels than this lowers proportionally less.
FULL_SHARE = 0.5
#: Smallest share of bright pixels the texture statistics are divided by.
MIN_SHARE = 1e-3
#: The detail (pixel minus base) of a bright pixel is multiplied by up to 1 + this.
DETAIL_BOOST = 1.2
#: The boost grows with the distance over the knee (soft start included), full from this (EV).
DETAIL_FULL_EV = 0.5
#: The amplification acts on at most this much (EV) of the detail.
DETAIL_LIMIT_EV = 0.5
#: Luminance below this counts as this much in the logarithm.
FLOOR = 2.0**-10


def _to_log2(luma: F32) -> F32:
    """Turn `luma`, floored at `FLOOR`, into its log2, in place; returns it."""
    np.maximum(luma, np.float32(FLOOR), out=luma)
    np.log2(luma, out=luma)
    return luma


def _resize(plane: F32, size: tuple[int, int], interpolation: int) -> F32:
    """`cv2.resize` of one plane to `size` (width, height); stays 2-D at any size."""
    result: F32 = cv2.resize(plane, size, interpolation=interpolation)
    return result.reshape(size[1], size[0])


def _radius(share: float, size: tuple[int, int]) -> int:
    """A window radius of `share` of the long side of `size`, at least one pixel."""
    return max(1, round(share * max(size)))


def _to_over_knee(base: F32) -> F32:
    """Turn `base` (EV) into how far it is above the knee, in place; returns it. 0 below, soft
    within `SOFT_EV` of the knee."""
    base -= np.float32(math.log2(KNEE))
    base += SOFT_EV
    np.maximum(base, 0, out=base)
    soft = base < 2 * SOFT_EV
    np.multiply(base, base, out=base, where=soft)
    np.divide(base, 4 * SOFT_EV, out=base, where=soft)
    np.subtract(base, SOFT_EV, out=base, where=~soft)
    return base


def _texture_weight(guide: F32, base: F32, bright: F32, size: tuple[int, int]) -> F32:
    """How much each neighbourhood of the reduced copy of `size` is to be lowered (0 to 1): by
    the standard deviation of the detail (`guide` minus `base`) of its `bright` pixels (1, else
    0) alone, so that an edge the base follows, or one against something dark, is not texture."""
    radius = _radius(TEXTURE_RADIUS, size)
    detail = (guide - base) * bright
    share = np.maximum(box_filter(bright, radius), MIN_SHARE)
    mean = box_filter(detail, radius) / share
    std = np.sqrt(np.maximum(box_filter(detail * detail, radius) / share - mean * mean, 0))
    weight = np.clip((std - TEXTURE_NONE) / (TEXTURE_FULL - TEXTURE_NONE), 0, 1)
    weight *= np.minimum(share / FULL_SHARE, 1)
    # twice: a smooth transition, as wide as the base's
    smooth = _radius(BASE_RADIUS, size)
    return box_filter(box_filter(weight.astype(np.float32), smooth), smooth)


def recover_highlights(exposed: F32) -> F32:
    """Amplify the detail of the bright pixels of `exposed` (scene-linear BGR float32, after the
    exposure gain) and lower textured bright areas towards the knee. One factor per pixel for all
    three channels. Changes the array in place and returns it."""
    height, width = exposed.shape[:2]
    factor = max(1.0, max(height, width) / WORK_SIDE)
    size = (max(1, round(width / factor)), max(1, round(height / factor)))

    def full_size(plane: F32) -> F32:
        return _resize(plane, (width, height), cv2.INTER_LINEAR)

    # the maps, on the reduced copy
    luma = luminance(exposed)
    small = _resize(luma, size, cv2.INTER_AREA)
    bright = (small > KNEE).astype(np.float32)
    guide = _to_log2(small)
    slope, offset = guided_coefficients(guide, guide, _radius(BASE_RADIUS, size), BASE_EPS)
    weight = _texture_weight(guide, slope * guide + offset, bright, size)

    # full size, as few planes at a time as possible: `luma` becomes the change in EV
    change = _to_log2(luma)
    base = full_size(slope)
    base *= change
    base += full_size(offset)
    change -= base  # the detail
    np.clip(change, -DETAIL_LIMIT_EV, DETAIL_LIMIT_EV, out=change)
    over = _to_over_knee(base)
    boost = np.minimum(over / DETAIL_FULL_EV, 1)
    boost *= DETAIL_BOOST
    change *= boost
    del boost
    over *= full_size(weight)  # now how much the pixel is lowered
    change -= over
    del over, base
    np.exp2(change, out=change)
    exposed *= change[..., None]
    return exposed

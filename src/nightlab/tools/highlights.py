"""Highlight recovery of `basic`: bright objects keep their structure through the tone curve.

A large exposure gain pushes a bright object in a darker scene into the flat shoulder of the
curve. Here, before the curve, a bright neighbourhood (an edge-aware blur of the luminance, the
"base") is lowered towards a knee and the detail around the base is amplified. A smooth bright
area has nothing to recover and would only turn flat, so the lowering is weighted by the texture
among the bright pixels. All of it works in EV (log2 of scene-linear luminance).

The maps are computed on a reduced copy and scaled back up, one plane at a time.
"""

import math

import cv2
import numpy as np

from nightlab.tools.colour import F32, luminance
from nightlab.tools.guided import box_filter, guided_filter

#: Long side of the reduced copy the maps are computed on.
WORK_SIDE = 1024
#: Neighbourhoods brighter than this (scene-linear) are lowered towards it, and only pixels
#: brighter than it count for the texture.
KNEE = 0.5
#: Half width (EV) of the soft start around the knee.
SOFT_EV = 0.5
#: Window radius of the base (guided filter), as a share of the long side.
BASE_RADIUS = 0.02
#: Regularisation of the guided filter (EV²): smaller differences than about 1 EV are smoothed.
BASE_EPS = 1.0
#: Window radius of the texture measure, as a share of the long side.
TEXTURE_RADIUS = 0.006
#: Texture is the standard deviation (EV) of the bright pixels: nothing is lowered up to
#: `TEXTURE_NONE`, the lowering is full from `TEXTURE_FULL`.
TEXTURE_NONE = 0.10
TEXTURE_FULL = 0.25
#: A window with a smaller share of bright pixels than this lowers proportionally less.
FULL_SHARE = 0.5
#: Smallest share of bright pixels the texture statistics are divided by.
MIN_SHARE = 1e-3
#: The detail (pixel minus base) of a bright neighbourhood is multiplied by up to 1 + this.
DETAIL_BOOST = 0.8
#: The boost grows with the distance over the knee (soft start included) and is full from this (EV).
DETAIL_FULL_EV = 0.5
#: Detail is amplified only up to this (EV): larger differences are edges.
DETAIL_LIMIT_EV = 1.5
#: Luminance below this counts as this much in the logarithm.
FLOOR = 2.0**-10


def _log2(luma: F32) -> F32:
    """log2 of `luma`, floored at `FLOOR` (a new array)."""
    result: F32 = np.maximum(luma, np.float32(FLOOR))
    np.log2(result, out=result)
    return result


def _resize(plane: F32, size: tuple[int, int], interpolation: int) -> F32:
    """`cv2.resize` of one plane to `size` (width, height); stays 2-D at any size."""
    result: F32 = cv2.resize(plane, size, interpolation=interpolation)
    return result.reshape(size[1], size[0])


def _radius(share: float, size: tuple[int, int]) -> int:
    """A window radius of `share` of the long side of `size`, at least one pixel."""
    return max(1, round(share * max(size)))


def _over_knee(base: F32) -> F32:
    """How far (EV) `base` is above the knee: 0 below, soft within `SOFT_EV` of it."""
    over = np.maximum(base - np.float32(math.log2(KNEE)) + SOFT_EV, 0)
    soft = np.where(over < 2 * SOFT_EV, over * over / (4 * SOFT_EV), over - SOFT_EV)
    return np.asarray(soft, dtype=np.float32)


def _texture_weight(luma: F32, size: tuple[int, int]) -> F32:
    """How much each neighbourhood is to be lowered (0 to 1), on a copy of `size`: by the
    standard deviation of the log luminance of its bright pixels alone, so that an edge against
    something dark is not texture."""
    radius = _radius(TEXTURE_RADIUS, size)

    def window_mean(plane: F32) -> F32:
        return box_filter(_resize(plane, size, cv2.INTER_AREA), radius)

    bright = (luma > KNEE).astype(np.float32)
    share = np.maximum(window_mean(bright), MIN_SHARE)
    logs = _log2(luma)
    logs *= bright
    del bright
    mean = window_mean(logs) / share
    logs *= logs
    std = np.sqrt(np.maximum(window_mean(logs) / share - mean * mean, 0))
    del logs
    weight = np.clip((std - TEXTURE_NONE) / (TEXTURE_FULL - TEXTURE_NONE), 0, 1)
    weight *= np.minimum(share / FULL_SHARE, 1)
    # twice: a smooth transition, as wide as the base's
    smooth = _radius(BASE_RADIUS, size)
    return box_filter(box_filter(weight.astype(np.float32), smooth), smooth)


def recover_highlights(exposed: F32) -> F32:
    """Lower the textured bright neighbourhoods of `exposed` (scene-linear BGR float32, after
    the exposure gain) towards the knee and amplify the detail inside bright neighbourhoods.
    One factor per pixel for all three channels. Changes the array in place and returns it."""
    height, width = exposed.shape[:2]
    factor = max(1.0, max(height, width) / WORK_SIDE)
    small = (max(1, round(width / factor)), max(1, round(height / factor)))

    def full_size(plane: F32) -> F32:
        return _resize(plane, (width, height), cv2.INTER_LINEAR)

    luma = luminance(exposed)
    guide = _log2(_resize(luma, small, cv2.INTER_AREA))
    base = guided_filter(guide, guide, _radius(BASE_RADIUS, small), BASE_EPS)
    del guide
    over = _over_knee(base)
    boost = DETAIL_BOOST * np.minimum(over / DETAIL_FULL_EV, 1).astype(np.float32)
    lowering = over * _texture_weight(luma, small)

    # the change in EV of each pixel, turned into its factor
    change = _log2(luma)
    del luma
    change -= full_size(base)
    np.clip(change, -DETAIL_LIMIT_EV, DETAIL_LIMIT_EV, out=change)
    change *= full_size(boost)
    change -= full_size(lowering)
    np.exp2(change, out=change)
    exposed *= change[..., None]
    return exposed

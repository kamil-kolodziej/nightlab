"""Highlight recovery of `basic`: bright objects keep their structure through the tone curve."""

import math

import cv2
import numpy as np

from nightlab.tools.colour import F32, luminance
from nightlab.tools.guided import guided_filter

#: Long side of the reduced copy the base is computed on.
WORK_SIDE = 1024
#: Neighbourhoods brighter than this (scene-linear) are lowered towards it.
KNEE = 0.5
#: Half width (EV) of the soft start around the knee.
SOFT_EV = 0.5
#: Window radius of the base (guided filter), as a share of the long side.
BASE_RADIUS = 0.02
#: Regularisation of the guided filter (EV²): smaller differences than about 1 EV are smoothed.
BASE_EPS = 1.0
#: Luminance below this counts as this much in the logarithm.
FLOOR = 2.0**-10


def _log2(luma: F32) -> F32:
    """log2 of `luma`, floored at `FLOOR` (a new array)."""
    result: F32 = np.maximum(luma, np.float32(FLOOR))
    np.log2(result, out=result)
    return result


def _over_knee(base: F32) -> F32:
    """How far (EV) `base` is above the knee: 0 below, soft within `SOFT_EV` of it."""
    over = np.maximum(base - np.float32(math.log2(KNEE)) + SOFT_EV, 0)
    soft = np.where(over < 2 * SOFT_EV, over * over / (4 * SOFT_EV), over - SOFT_EV)
    return np.asarray(soft, dtype=np.float32)


def recover_highlights(exposed: F32) -> F32:
    """Lower the bright neighbourhoods of `exposed` (scene-linear BGR float32, after the
    exposure gain) towards the knee. Changes the array in place and returns it."""
    height, width = exposed.shape[:2]
    factor = max(1.0, max(height, width) / WORK_SIDE)
    size = (max(1, round(width / factor)), max(1, round(height / factor)))
    luma = luminance(exposed)
    guide = _log2(cv2.resize(luma, size, interpolation=cv2.INTER_AREA))
    del luma
    base = guided_filter(guide, guide, max(1, round(BASE_RADIUS * max(size))), BASE_EPS)
    ev = cv2.resize(_over_knee(base), (width, height), interpolation=cv2.INTER_LINEAR)
    np.negative(ev, out=ev)
    np.exp2(ev, out=ev)
    exposed *= ev.reshape(height, width, 1)
    return exposed

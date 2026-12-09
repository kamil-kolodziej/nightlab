"""Overlapping tiles blended with linear ramps (shared by the AI denoisers).

The image is cut into cores of `tile - 2 * overlap` pixels. A model sees each core plus
`overlap` pixels on every side (mirror-padded at the image edge) and only the middle of its
output is trusted. Across every boundary between two cores the neighbouring tiles fade into
each other over `2 * overlap` pixels; the two ramps add up to 1, so the blend is seamless.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[Any]
Indices = NDArray[Any]


def mirror_index(i: Indices, n: int) -> Indices:
    """Reflect indices into `[0, n)` periodically; the edge sample is not repeated, so the
    parity of an index is kept when the period `2 * (n - 1)` is even."""
    if n <= 1:
        return np.zeros_like(i)
    period = 2 * (n - 1)
    folded = np.abs(i) % period
    return np.where(folded >= n, period - folded, folded)


def mirror_in_range(i: Indices, low: int, high: int) -> Indices:
    """Like `mirror_index`, inside the sub-range `[low, high)`."""
    return low + mirror_index(i - low, high - low)


@dataclass(frozen=True)
class Span:
    """The core `[start, end)` of one tile along an axis, and whether neighbours exist."""

    start: int
    end: int
    has_prev: bool
    has_next: bool


def tile_spans(extent: int, step: int) -> list[Span]:
    starts = range(0, extent, step)
    return [
        Span(start, min(start + step, extent), start > 0, start + step < extent) for start in starts
    ]


def _weights(span: Span, scale: int, overlap: int, low: int, high: int) -> F32:
    """Blend weights of one tile along an axis, for output positions `[low, high)`."""
    seam = overlap * scale
    position = np.arange(low, high, dtype=np.float32)
    weight = np.ones(high - low, dtype=np.float32)
    if span.has_prev:
        edge = span.start * scale - seam
        weight = np.minimum(weight, (position - edge + 0.5) / (2 * seam))
    if span.has_next:
        edge = span.end * scale - seam
        fade = 1.0 - (position - edge + 0.5) / (2 * seam)
        weight = np.where(position >= edge, np.minimum(weight, fade), weight)
    return np.asarray(np.clip(weight, 0.0, 1.0), dtype=np.float32)


def blend_tiles(
    shape: tuple[int, int, int],
    tile: int,
    overlap: int,
    scale: int,
    produce: Callable[[int, int], F32],
) -> F32:
    """Assemble an image of `shape` = (channels, height, width) from model output tiles.

    `produce(y0, x0)` is given the top-left corner of a tile core in input pixels and returns
    the model output for the window starting `overlap` pixels before it: an array of
    (channels, tile * scale, tile * scale). The output is `scale` times larger than the input
    (`shape` is the output shape).
    """
    if tile < 4 * overlap:
        raise ValueError(f"tile {tile} is too small for an overlap of {overlap} (need >= 4x)")
    channels, out_h, out_w = shape
    step = tile - 2 * overlap
    result = np.zeros(shape, dtype=np.float32)
    rows = tile_spans(out_h // scale, step)
    cols = tile_spans(out_w // scale, step)
    for row in rows:
        y_low = max(0, (row.start - (overlap if row.has_prev else 0)) * scale)
        y_high = min(out_h, (row.end + (overlap if row.has_next else 0)) * scale)
        wy = _weights(row, scale, overlap, y_low, y_high)
        for col in cols:
            x_low = max(0, (col.start - (overlap if col.has_prev else 0)) * scale)
            x_high = min(out_w, (col.end + (overlap if col.has_next else 0)) * scale)
            wx = _weights(col, scale, overlap, x_low, x_high)
            pixels = produce(row.start, col.start)
            if pixels.shape != (channels, tile * scale, tile * scale):
                raise ValueError(f"the model returned {pixels.shape}, expected a full tile")
            y_origin = (row.start - overlap) * scale
            x_origin = (col.start - overlap) * scale
            window = pixels[
                :, y_low - y_origin : y_high - y_origin, x_low - x_origin : x_high - x_origin
            ]
            result[:, y_low:y_high, x_low:x_high] += window * (wy[:, None] * wx[None, :])
    return result

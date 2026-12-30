"""The lens correction data a Sony camera stores in its ARW files.

The raw SubIFD of the TIFF structure holds, for the shot, two arrays of signed 16-bit values:
radial distortion (tag 0x7037) and lateral chromatic aberration (tag 0x7035). Element 0 is the
number of values that follow (n for distortion, 2n for chromatic aberration: n for red, then n
for blue); the rest of the array is padding. Only the headers and these arrays are read.

Knot i lies at (i + 0.5) / (n - 1) of the half-diagonal of the sensor's whole 3:2 frame, also
when the picture was cropped to another shape in the camera. The distortion factor there is
1 + d * 2^-14, and red and blue multiply it by 1 + c * 2^-21. Between knots the factor is
linear, beyond the ends constant. A corrected pixel at radius r from the centre is taken from
the same ray at radius r * z * factor(r * z), with one z for each picture.
"""

import math
import os
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from numpy.typing import NDArray

MAX_KNOTS = 16
#: Far more than a camera writes: a larger count means the file is not what it seems.
MAX_ENTRIES = 512
MAX_SUBIFDS = 8
#: A distortion value of -2**14 or less would give a factor of zero or less.
_MIN_DISTORTION = -(2**14) + 1
#: Upper end of the search for z (a real lens needs a value close to 1).
_MAX_ZOOM = 4.0
#: Shape of the Sony sensors that record these data.
_SENSOR_ASPECT = 1.5

_SUBIFDS = 0x014A
_CHROMATIC = 0x7035
_DISTORTION = 0x7037
_LONG, _IFD = 4, 13  # field types of a SubIFD pointer
_SIGNED_SHORT = 8

#: tag -> (field type, number of items, the four bytes of the value or of its offset)
_Entries = dict[int, tuple[int, int, bytes]]


@dataclass(frozen=True)
class SonyCorrection:
    """The stored knot values, from the centre of the picture outwards."""

    distortion: tuple[int, ...]
    red: tuple[int, ...]
    blue: tuple[int, ...]


def read_correction(path: Path) -> SonyCorrection | None:
    """The correction data of the raw file `path`, or None if there are none to use.

    None also covers a file that cannot be read, is not a TIFF or does not follow the layout,
    and data that are all zero. Nothing is raised for the content of the file.
    """
    try:
        with path.open("rb") as fh:
            return _parse(fh)
    except (OSError, struct.error):
        return None


def _parse(fh: BinaryIO) -> SonyCorrection | None:
    head = fh.read(8)
    order = {b"II": "<", b"MM": ">"}.get(head[:2])
    if order is None:
        return None
    magic, ifd0 = struct.unpack(order + "HI", head[2:])
    if magic != 42:
        return None
    for offset in _subifd_offsets(fh, order, ifd0):
        tags = _entries(fh, order, offset)
        if _CHROMATIC in tags and _DISTORTION in tags:
            return _correction(
                _values(fh, order, tags[_DISTORTION]), _values(fh, order, tags[_CHROMATIC])
            )
    return None


def _subifd_offsets(fh: BinaryIO, order: str, ifd0: int) -> tuple[int, ...]:
    """Where the SubIFDs of IFD0 are. Only IFD0 is followed, so there can be no loop."""
    entry = _entries(fh, order, ifd0).get(_SUBIFDS)
    if entry is None:
        return ()
    kind, count, value = entry
    if kind not in (_LONG, _IFD) or not 1 <= count <= MAX_SUBIFDS:
        return ()
    if count > 1:
        (table,) = struct.unpack(order + "I", value)
        fh.seek(table)
        value = fh.read(4 * count)
    return struct.unpack(f"{order}{count}I", value)


def _entries(fh: BinaryIO, order: str, offset: int) -> _Entries:
    fh.seek(offset)
    (count,) = struct.unpack(order + "H", fh.read(2))
    if count > MAX_ENTRIES:
        return {}
    data = fh.read(12 * count)
    if len(data) != 12 * count:
        return {}
    return {tag: (kind, n, v) for tag, kind, n, v in struct.iter_unpack(order + "HHI4s", data)}


def _values(fh: BinaryIO, order: str, entry: tuple[int, int, bytes]) -> tuple[int, ...]:
    """The values of a counted array, without its count and padding; empty if it does not fit."""
    kind, count, value = entry
    # an array of up to two elements would sit in the entry itself and is too short anyway
    if kind != _SIGNED_SHORT or count <= 2:
        return ()
    (offset,) = struct.unpack(order + "I", value)
    if offset + 2 * count > fh.seek(0, os.SEEK_END):
        return ()
    fh.seek(offset)
    (number,) = struct.unpack(order + "h", fh.read(2))
    if not 0 < number <= min(2 * MAX_KNOTS, count - 1):
        return ()
    return struct.unpack(f"{order}{number}h", fh.read(2 * number))


def _correction(distortion: tuple[int, ...], chromatic: tuple[int, ...]) -> SonyCorrection | None:
    knots = len(distortion)
    if not 2 <= knots <= MAX_KNOTS or len(chromatic) != 2 * knots:
        return None
    if min(distortion) < _MIN_DISTORTION or not any(distortion + chromatic):
        return None
    return SonyCorrection(distortion, chromatic[:knots], chromatic[knots:])


def sample_coordinates(
    correction: SonyCorrection, width: int, height: int
) -> Callable[[int, int], NDArray[Any]]:
    """Where the pixels of a corrected `width` x `height` picture are taken from.

    The result is called with the first row and the number of rows of a strip and returns
    float32 coordinates of shape rows x width x 3 (R, G, B) x 2 (x, y).
    """
    cx, cy = (width - 1) / 2, (height - 1) / 2
    # the camera crops around the centre of the sensor: the side it cut completes 3:2 again
    long, short = max(width, height), min(width, height)
    frame_long = max(long, short * _SENSOR_ASPECT)
    frame_short = max(short, long / _SENSOR_ASPECT)
    unit = math.hypot(frame_long - 1, frame_short - 1) / 2  # half the whole frame's diagonal
    count = len(correction.distortion)
    knots = (np.arange(count) + 0.5) / (count - 1)
    green = 1 + np.array(correction.distortion) * 2.0**-14
    red, blue = (green * (1 + np.array(c) * 2.0**-21) for c in (correction.red, correction.blue))
    side = max(min(cx, cy) / unit, 1e-6)
    zoom = _zoom(knots, green, side, max(math.hypot(cx, cy) / unit, side))

    def strip(top: int, rows: int) -> NDArray[Any]:
        dx = np.arange(width) - cx
        dy = (np.arange(top, top + rows) - cy)[:, None]
        radius = np.hypot(dx, dy) * (zoom / unit)
        out = np.empty((rows, width, 3, 2), dtype=np.float32)
        for channel, factor in enumerate((red, green, blue)):
            scale = zoom * np.interp(radius, knots, factor)
            out[:, :, channel, 0] = cx + dx * scale
            out[:, :, channel, 1] = cy + dy * scale
        return out

    return strip


def _zoom(knots: NDArray[Any], factor: NDArray[Any], side: float, corner: float) -> float:
    """The z for which no pixel of the green picture is taken from outside the picture.

    Radii are in the unit of the knots; `side` is that of the middle of the picture's longer
    sides, `corner` that of its corners. On the ray of a pixel at radius r the picture ends at
    max(r, side) or further out, and every value from `side` to `corner` is the radius of some
    border point. It is the largest such z, except for curves that fold back (r * factor(r)
    not rising), where the result still keeps inside but may not be the largest.
    """

    def reach(zoom: float) -> float:
        """The largest source radius as a share of the radius where the picture ends."""
        r = np.append(np.linspace(0, corner, 1025), side)
        source = r * zoom * np.interp(r * zoom, knots, factor)
        return float(np.max(source / np.maximum(r, side)))

    low, high = 0.0, _MAX_ZOOM
    for _ in range(40):
        middle = (low + high) / 2
        if reach(middle) <= 1:
            low = middle
        else:
            high = middle
    return low

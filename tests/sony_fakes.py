"""Small TIFF-structured files with the lens correction tags of a Sony raw SubIFD."""

import struct
from collections.abc import Sequence
from pathlib import Path

CHROMATIC = 0x7035
DISTORTION = 0x7037
SIGNED_SHORT = 8


def counted(values: Sequence[int], padding: int = 2) -> list[int]:
    """The array as the camera stores it: the number of values, the values, unused elements."""
    return [len(values), *values, *[0] * padding]


def tiff(
    tags: dict[int, Sequence[int]],
    order: str = "<",
    kind: int = SIGNED_SHORT,
    empty_subifds: int = 0,
) -> bytes:
    """IFD0 pointing at its SubIFDs; the last of them holds `tags` as 16-bit arrays."""
    mark = {"<": b"II", ">": b"MM"}[order]
    subifds = empty_subifds + 1
    ifd0_end = 8 + 2 + 2 * 12 + 4
    table_size = 4 * subifds if subifds > 1 else 0
    first = ifd0_end + table_size
    offsets = [first + 6 * i for i in range(subifds)]  # an empty IFD takes six bytes
    target = offsets[-1]
    data_at = target + 2 + 12 * len(tags) + 4

    out = mark + struct.pack(order + "HI", 42, 8)
    out += struct.pack(order + "H", 2)
    out += struct.pack(order + "HHII", 0x0100, 4, 1, 6000)
    out += struct.pack(order + "HHII", 0x014A, 4, subifds, ifd0_end if table_size else target)
    out += struct.pack(order + "I", 0)
    if table_size:
        out += struct.pack(f"{order}{subifds}I", *offsets)
    out += struct.pack(order + "HI", 0, 0) * empty_subifds
    entries, data = b"", b""
    for tag, values in sorted(tags.items()):
        entries += struct.pack(order + "HHII", tag, kind, len(values), data_at + len(data))
        data += struct.pack(f"{order}{len(values)}h", *values)
    return out + struct.pack(order + "H", len(tags)) + entries + struct.pack(order + "I", 0) + data


def write_sony_raw(
    path: Path,
    distortion: Sequence[int],
    red: Sequence[int] | None = None,
    blue: Sequence[int] | None = None,
    order: str = "<",
) -> Path:
    """A file with valid correction data; red and blue default to no chromatic aberration."""
    none = [0] * len(distortion)
    chromatic = [*(red or none), *(blue or none)]
    path.write_bytes(tiff({CHROMATIC: counted(chromatic), DISTORTION: counted(distortion)}, order))
    return path

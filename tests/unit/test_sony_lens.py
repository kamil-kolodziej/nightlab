"""Lens correction data stored in Sony raw files."""

import struct
from pathlib import Path

import pytest

from nightlab.tools.sony_lens import SonyCorrection, read_correction
from tests.sony_fakes import CHROMATIC, DISTORTION, counted, tiff, write_sony_raw


@pytest.mark.parametrize("order", ["<", ">"])
def test_the_correction_data_are_read_in_both_byte_orders(tmp_path: Path, order: str) -> None:
    raw = write_sony_raw(
        tmp_path / "A.ARW", [1, -200, -700], red=[5, 6, -7], blue=[-8, 9, 10], order=order
    )
    assert read_correction(raw) == SonyCorrection((1, -200, -700), (5, 6, -7), (-8, 9, 10))


GOOD = {CHROMATIC: counted([1, 2, 3, 4]), DISTORTION: counted([5, 6])}


def read_bytes(tmp_path: Path, data: bytes) -> SonyCorrection | None:
    path = tmp_path / "A.ARW"
    path.write_bytes(data)
    return read_correction(path)


def test_the_right_subifd_is_found_among_several(tmp_path: Path) -> None:
    found = read_bytes(tmp_path, tiff(GOOD, empty_subifds=2))
    assert found == SonyCorrection((5, 6), (1, 2), (3, 4))


@pytest.mark.parametrize(
    "tags",
    [
        {DISTORTION: GOOD[DISTORTION]},  # one of the two tags missing
        {CHROMATIC: GOOD[CHROMATIC]},
        {**GOOD, DISTORTION: counted([5])},  # fewer than two knots
        {CHROMATIC: counted([1] * 34), DISTORTION: counted([1] * 17)},  # more than sixteen
        {**GOOD, CHROMATIC: counted([1, 2, 3])},  # chromatic count is not twice the knots
        {**GOOD, CHROMATIC: counted([1] * 6)},
        {**GOOD, DISTORTION: [2, 5]},  # array shorter than its count says
        {**GOOD, CHROMATIC: [4, 1, 2, 3]},
        {**GOOD, DISTORTION: [-2, 5, 6]},  # absurd counts
        {**GOOD, DISTORTION: [32767, 5, 6]},
        {**GOOD, DISTORTION: []},
        {**GOOD, DISTORTION: counted([0, -16384])},  # a factor of zero or less
    ],
)
def test_data_that_do_not_fit_the_layout_give_none(
    tmp_path: Path, tags: dict[int, list[int]]
) -> None:
    assert read_bytes(tmp_path, tiff(tags)) is None


def test_another_field_type_gives_none(tmp_path: Path) -> None:
    assert read_bytes(tmp_path, tiff(GOOD, kind=3)) is None


def test_all_values_zero_give_none(tmp_path: Path) -> None:
    raw = write_sony_raw(tmp_path / "A.ARW", [0, 0, 0])
    assert read_correction(raw) is None


def test_chromatic_data_alone_are_enough(tmp_path: Path) -> None:
    raw = write_sony_raw(tmp_path / "A.ARW", [0, 0], red=[7, 7])
    assert read_correction(raw) == SonyCorrection((0, 0), (7, 7), (0, 0))


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"x",
        b"II*\0",  # header cut off
        b"not a TIFF file at all",
        b"XX" + tiff(GOOD)[2:],  # neither byte order mark
        b"II+\0" + tiff(GOOD)[4:],  # not the classic TIFF version
        b"II*\0" + struct.pack("<I", 0xFFFFFFF0),  # IFD0 outside the file
        b"II*\0" + struct.pack("<IH", 8, 0xFFFF),  # absurd number of entries
        b"II*\0" + struct.pack("<IHI", 8, 0, 0),  # no SubIFD at all
        # a SubIFD pointer that leads back to IFD0
        b"II*\0" + struct.pack("<IHHHIII", 8, 1, 0x014A, 4, 1, 8, 0),
        # an absurd number of SubIFDs
        b"II*\0" + struct.pack("<IHHHIII", 8, 1, 0x014A, 4, 0xFFFFFFFF, 8, 0),
        # a SubIFD table outside the file
        b"II*\0" + struct.pack("<IHHHIII", 8, 1, 0x014A, 4, 2, 5000, 0),
        # a SubIFD outside the file
        b"II*\0" + struct.pack("<IHHHIII", 8, 1, 0x014A, 4, 1, 5000, 0),
        # a SubIFD tag of another field type
        b"II*\0" + struct.pack("<IHHHIII", 8, 1, 0x014A, 2, 1, 8, 0),
    ],
)
def test_a_broken_file_gives_none(tmp_path: Path, data: bytes) -> None:
    assert read_bytes(tmp_path, data) is None


def test_every_truncation_of_a_good_file_gives_none(tmp_path: Path) -> None:
    data = tiff(GOOD, empty_subifds=1)
    assert read_bytes(tmp_path, data) is not None
    for length in range(len(data)):
        assert read_bytes(tmp_path, data[:length]) is None, length


def test_an_array_offset_outside_the_file_gives_none(tmp_path: Path) -> None:
    data = tiff(GOOD)
    offset = struct.pack("<I", len(data) - 2 * len(GOOD[DISTORTION]))  # the last array
    assert data.count(offset) == 1
    assert read_bytes(tmp_path, data.replace(offset, struct.pack("<I", 0xFFFFFF00))) is None


def test_a_missing_file_or_a_directory_gives_none(tmp_path: Path) -> None:
    assert read_correction(tmp_path / "missing.ARW") is None
    assert read_correction(tmp_path) is None

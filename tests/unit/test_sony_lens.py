"""Lens correction data stored in Sony raw files."""

import struct
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from nightlab.tools import lens
from nightlab.tools.sony_lens import SonyCorrection, read_correction
from tests.lens_fakes import FakeModifier, install_lensfun, sample_meta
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


# Geometry. The pictures are 161x121 (centre 80,60) unless said otherwise: completed to the
# 3:2 frame they are 181.5x121, so the unit of the knots is 108.375 pixels, the middle of the
# long sides lies at 0.5536 and the corners at 0.9227. With two knots,
# at 0.5 and 1.5 of that unit, a last value of -2048 makes the factor fall from 1 to 0.875
# between them (barrel), +2048 rise to 1.125 (pincushion).

UNKNOWN_LENS = "Mystery Prime 85mm"
SONY_PROFILE = "Sony correction data in the RAW (distortion, chromatic aberration)"


def sampled_from(
    monkeypatch: pytest.MonkeyPatch, raw: Path, width: int = 161, height: int = 121
) -> tuple[Any, Any]:
    """For every corrected pixel and channel, the x and the y it was taken from: corrected
    coordinate ramps, with a lens that lensfun does not know."""
    install_lensfun(monkeypatch)
    planes = []
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    for ramp in (xs, ys):
        image = np.dstack([ramp, ramp, ramp])
        result = lens.apply_lens_correction(image, sample_meta(lens_model=UNKNOWN_LENS), raw=raw)
        assert result.hint is None and result.profile == SONY_PROFILE
        planes.append(result.image)
    return planes[0], planes[1]


def assert_samples(
    planes: tuple[Any, Any], expected: dict[tuple[int, int], tuple[float, float]]
) -> None:
    xs, ys = planes
    for (x, y), source in expected.items():
        found = (float(xs[y, x, 1]), float(ys[y, x, 1]))  # the green channel
        assert found == pytest.approx(source, abs=0.15), (x, y)


def test_barrel_distortion_is_undone_up_to_the_short_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # z = 1.007259 solves z * factor(0.5536 z) = 1: the middle of the long sides reaches the edge
    raw = write_sony_raw(tmp_path / "A.ARW", [0, -2048])
    assert_samples(
        sampled_from(monkeypatch, raw),
        {
            (80, 0): (80, 0.0),
            (80, 120): (80, 120.0),
            (80, 60): (80, 60),
            (110, 60): (110.22, 60),
            (0, 60): (1.87, 60),
            (0, 0): (3.74, 2.81),
            (160, 120): (156.26, 117.19),
        },
    )


def test_pincushion_distortion_is_undone_up_to_the_corners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # z = 0.954563 solves z * factor(0.9227 z) = 1: the corners reach the corners
    raw = write_sony_raw(tmp_path / "A.ARW", [0, 2048])
    assert_samples(
        sampled_from(monkeypatch, raw),
        {
            (0, 0): (0.0, 0.0),
            (160, 120): (160.0, 120.0),
            (80, 0): (80, 2.52),
            (0, 60): (1.68, 60),
            (110, 60): (108.64, 60),
        },
    )


def test_a_portrait_picture_is_limited_by_its_short_side_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = write_sony_raw(tmp_path / "A.ARW", [0, -2048])
    assert_samples(
        sampled_from(monkeypatch, raw, width=121, height=161),
        {(0, 80): (0.0, 80), (120, 80): (120.0, 80), (60, 0): (60, 1.87)},
    )


def test_a_factor_that_peaks_between_the_corners_and_the_sides_stays_inside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # knots at 0.25, 0.75 and 1.25; z = 1/1.125: a point of the top edge near column 149
    # reaches the edge, while the corners and the side middles stay inside
    raw = write_sony_raw(tmp_path / "A.ARW", [0, 2048, 0])
    assert_samples(
        sampled_from(monkeypatch, raw),
        {(149, 0): (149.0, 0.0), (0, 0): (1.25, 0.94), (80, 0): (80, 3.44)},
    )


def test_red_and_blue_are_scaled_on_their_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 16384 * 2^-21 = 1/128: red is taken further out, blue further in, green stays
    raw = write_sony_raw(tmp_path / "A.ARW", [0, 0], red=[16384, 16384], blue=[-16384, -16384])
    xs, ys = sampled_from(monkeypatch, raw)
    blue, green, red = (float(v) for v in xs[60, 150])  # 70 pixels right of the centre
    assert (red, green, blue) == pytest.approx((150.55, 150, 149.45), abs=0.15)
    blue, green, red = (float(v) for v in ys[10, 80])  # 50 pixels above it
    assert (red, green, blue) == pytest.approx((9.61, 10, 10.39), abs=0.15)


def test_the_chromatic_factor_multiplies_the_distortion_factor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a distortion factor of 2 everywhere (z = 0.5, green stays): red is 1/128 further out than
    # green, not 1/128 of the undistorted radius
    both = [16384, 16384]
    raw = write_sony_raw(tmp_path / "A.ARW", both, red=both, blue=[-16384, -16384])
    xs, _ = sampled_from(monkeypatch, raw)
    blue, green, red = (float(v) for v in xs[60, 150])  # 70 pixels right of the centre
    assert (red, green, blue) == pytest.approx((150.55, 150, 149.45), abs=0.15)


def cropped_sources(
    monkeypatch: pytest.MonkeyPatch, raw: Path, frame: tuple[int, int], crop: tuple[int, int]
) -> tuple[Any, Any]:
    """Where the corrected pixels come from, as x and y in the whole `frame`, for the frame
    and for its centre `crop` (both (width, height)). Green channel."""
    install_lensfun(monkeypatch)
    meta = sample_meta(lens_model=UNKNOWN_LENS)
    left, top = (frame[0] - crop[0]) // 2, (frame[1] - crop[1]) // 2
    ys, xs = np.mgrid[0 : frame[1], 0 : frame[0]].astype(np.float32)
    whole, part = [], []
    for ramp in (xs, ys):
        image = np.dstack([ramp, ramp, ramp])
        inner = image[top : top + crop[1], left : left + crop[0]]
        whole.append(lens.apply_lens_correction(image, meta, raw=raw).image[:, :, 1])
        part.append(lens.apply_lens_correction(inner, meta, raw=raw).image[:, :, 1])
    return np.dstack(whole), np.dstack(part)


@pytest.mark.parametrize("last", [-2048, 2048])
@pytest.mark.parametrize(
    ("frame", "crop"),
    [
        ((300, 200), (300, 168)),  # 16:9
        ((300, 200), (200, 200)),  # 1:1
        ((200, 300), (168, 300)),  # 9:16, held upright
        ((200, 300), (200, 200)),
    ],
)
def test_a_crop_is_corrected_like_the_middle_of_the_whole_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frame: tuple[int, int],
    crop: tuple[int, int],
    last: int,
) -> None:
    raw = write_sony_raw(tmp_path / "A.ARW", [0, last])
    whole, part = cropped_sources(monkeypatch, raw, frame, crop)
    width, height = crop
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    xs, ys = xs - (width - 1) / 2, ys - (height - 1) / 2

    def difference(scale: float) -> float:
        """Largest distance to the whole frame's result, enlarged by `scale` about the centre."""
        map_x = (frame[0] - 1) / 2 + np.float32(scale) * xs
        map_y = (frame[1] - 1) / 2 + np.float32(scale) * ys
        inside = (np.abs(np.float32(scale) * xs) <= (frame[0] - 1) / 2) & (
            np.abs(np.float32(scale) * ys) <= (frame[1] - 1) / 2
        )
        sampled = cv2.remap(whole, map_x, map_y, cv2.INTER_LINEAR)
        return float(np.abs(sampled - part)[inside].max())

    low, high = 0.9, 1.1
    for _ in range(3):
        steps = np.linspace(low, high, 21)
        best = float(min(steps, key=difference))
        low, high = best - (steps[1] - steps[0]), best + (steps[1] - steps[0])
    assert difference(best) < 0.2
    # the zoom is the crop's own: the picture reaches the edge of the crop, not beyond
    left, top = (frame[0] - width) // 2, (frame[1] - height) // 2
    margin = min(
        float(part[:, :, 0].min()) - left,
        left + width - 1 - float(part[:, :, 0].max()),
        float(part[:, :, 1].min()) - top,
        top + height - 1 - float(part[:, :, 1].max()),
    )
    assert margin == pytest.approx(0, abs=0.15)


def noise(height: int = 121, width: int = 161) -> Any:
    return np.random.default_rng(0).random((height, width, 3), dtype=np.float32)


def test_strips_give_the_same_picture_and_leave_the_input_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_lensfun(monkeypatch)
    raw = write_sony_raw(tmp_path / "A.ARW", [0, -2048], red=[900, 900], blue=[-900, -900])
    meta = sample_meta(lens_model=UNKNOWN_LENS)
    image = noise()
    before = image.copy()
    whole = lens.apply_lens_correction(image, meta, raw=raw).image
    monkeypatch.setattr(lens, "MAX_STRIP_PIXELS", 161 * 7)
    striped = lens.apply_lens_correction(image, meta, raw=raw).image
    assert np.array_equal(striped, whole)
    assert np.array_equal(image, before)
    assert whole.dtype == np.float32 and whole.min() >= 0


def barrel(tmp_path: Path) -> Path:
    return write_sony_raw(tmp_path / "A.ARW", [0, -2048])


@pytest.mark.parametrize(
    ("meta", "lensfun_data", "vignetting"),
    [
        ({"model": "ZZ-9"}, (True, True), 1.0),  # camera unknown
        ({}, (False, False), 1.0),  # a profile without any calibration data
        ({}, (False, True), 0.0),  # vignetting data only, and that correction is off
    ],
)
def test_the_raw_data_are_used_when_lensfun_has_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    meta: dict[str, Any],
    lensfun_data: tuple[bool, bool],
    vignetting: float,
) -> None:
    install_lensfun(monkeypatch)
    FakeModifier.distortion, FakeModifier.vignetting = lensfun_data
    image = noise()
    result = lens.apply_lens_correction(
        image, sample_meta(**meta), vignetting=vignetting, raw=barrel(tmp_path)
    )
    assert result.hint is None and result.profile == SONY_PROFILE
    assert not np.array_equal(result.image, image)


@pytest.mark.parametrize("lensfun_data", [(True, True), (True, False), (False, True)])
def test_a_lensfun_profile_that_corrected_anything_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lensfun_data: tuple[bool, bool]
) -> None:
    install_lensfun(monkeypatch)
    FakeModifier.distortion, FakeModifier.vignetting = lensfun_data
    image = noise()
    result = lens.apply_lens_correction(image, sample_meta(), raw=barrel(tmp_path))
    without_raw = lens.apply_lens_correction(image, sample_meta())
    assert result.profile == "Example Zoom 18-55mm"
    assert np.array_equal(result.image, without_raw.image)


def test_vignetting_has_no_effect_on_the_raw_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_lensfun(monkeypatch)
    meta, raw = sample_meta(lens_model=UNKNOWN_LENS), barrel(tmp_path)
    image = noise()
    full = lens.apply_lens_correction(image, meta, vignetting=1.0, raw=raw).image
    off = lens.apply_lens_correction(image, meta, vignetting=0.0, raw=raw).image
    assert np.array_equal(full, off)


@pytest.mark.parametrize(
    ("meta", "hint"),
    [
        ({"lens_model": UNKNOWN_LENS}, f"lens not in lensfun database: {UNKNOWN_LENS}"),
        ({"model": "ZZ-9"}, "camera not in lensfun database: EXAMPLE ZZ-9"),
    ],
)
def test_a_raw_without_the_data_keeps_the_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, meta: dict[str, Any], hint: str
) -> None:
    install_lensfun(monkeypatch)
    raw = tmp_path / "A.ARW"
    raw.write_bytes(b"x")
    image = noise()
    result = lens.apply_lens_correction(image, sample_meta(**meta), raw=raw)
    assert result.image is image and result.hint == hint and result.profile is None


@pytest.mark.parametrize("meta", [{"lens_model": None}, {"focal_length": None}])
def test_the_lens_and_the_focal_length_have_to_be_known(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, meta: dict[str, Any]
) -> None:
    install_lensfun(monkeypatch)
    image = noise()
    result = lens.apply_lens_correction(image, sample_meta(**meta), raw=barrel(tmp_path))
    assert result.image is image and result.hint is not None and result.profile is None


@pytest.mark.parametrize("error", [ImportError("no lensfunpy"), RuntimeError("corrupt database")])
def test_without_a_working_lensfun_nothing_is_corrected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def broken() -> object:
        raise error

    lens.clear_database()
    monkeypatch.setattr(lens, "_lensfun", broken)
    image = noise()
    result = lens.apply_lens_correction(image, sample_meta(), raw=barrel(tmp_path))
    assert result.image is image and result.hint is not None and str(error) in result.hint

"""Lens correction (distortion, chromatic aberration, vignetting) with a fake lensfun."""

from typing import Any

import cv2
import numpy as np
import pytest

from nightlab.tools import lens
from tests.lens_fakes import FakeLensfun, FakeModifier, distort, install_lensfun, sample_meta


def grid(height: int = 120, width: int = 160) -> np.ndarray:  # type: ignore[type-arg]
    """White background with dark horizontal and vertical lines, as float32 BGR."""
    image = np.ones((height, width, 3), dtype=np.float32)
    for offset in range(0, 5):  # lines five pixels wide, so that resampling keeps them
        image[offset::20, :] = 0.0
        image[:, offset::20] = 0.0
    return cv2.GaussianBlur(image, (0, 0), 1.0)


def test_distortion_is_corrected(monkeypatch: pytest.MonkeyPatch) -> None:
    install_lensfun(monkeypatch)
    FakeModifier.vignetting = False
    straight = grid()
    distorted = distort(straight)
    result = lens.apply_lens_correction(distorted, sample_meta())
    assert result.hint is None
    inner = (slice(35, -35), slice(45, -45))  # the border samples outside the frame
    before = np.abs(distorted - straight)[inner].mean()
    after = np.abs(result.image - straight)[inner].mean()
    assert before > 0.02 and after < before / 3


def test_resampling_never_produces_negative_values(monkeypatch: pytest.MonkeyPatch) -> None:
    install_lensfun(monkeypatch)
    hard = np.ones((120, 160, 3), dtype=np.float32)
    hard[::7, :] = 0.0  # hard black lines: bicubic resampling undershoots next to them
    hard[:, ::9] = 0.0
    result = lens.apply_lens_correction(hard, sample_meta())
    assert result.image.min() >= 0.0 and np.isfinite(result.image).all()


def test_vignetting_is_flattened(monkeypatch: pytest.MonkeyPatch) -> None:
    install_lensfun(monkeypatch)
    FakeModifier.distortion = False
    height, width = 60, 80
    ys, xs = np.mgrid[0:height, 0:width]
    from tests.lens_fakes import VIGNETTE, radius2

    falloff = (1 - VIGNETTE * radius2(xs, ys, width, height)).astype(np.float32)
    vignetted = (0.5 * falloff)[:, :, None].repeat(3, axis=2).astype(np.float32)
    result = lens.apply_lens_correction(vignetted, sample_meta())
    assert vignetted.max() - vignetted.min() > 0.1  # the input is not flat
    assert np.ptp(result.image) < 0.01 and result.image.mean() == pytest.approx(0.5, abs=0.01)


def test_input_array_is_not_modified(monkeypatch: pytest.MonkeyPatch) -> None:
    install_lensfun(monkeypatch)
    image = grid()
    before = image.copy()
    lens.apply_lens_correction(image, sample_meta())
    assert np.array_equal(image, before)


def test_channels_are_mapped_from_bgr_to_lensfun_rgb_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_lensfun(monkeypatch)
    FakeModifier.tca = True  # lensfun channel 0 (red) is shifted outwards, 2 (blue) inwards
    FakeModifier.vignetting = False
    height, width = 100, 200
    ramp = np.tile(np.linspace(0, 1, width, dtype=np.float32), (height, 1))
    image = np.stack([ramp, ramp, ramp], axis=2)
    result = lens.apply_lens_correction(image, sample_meta()).image
    # in the right part of the frame the red channel (index 2 in BGR) samples further out
    row = height // 2
    assert result[row, 150, 2] > result[row, 150, 1] > result[row, 150, 0]


def test_unknown_lens_leaves_the_image_and_gives_a_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    install_lensfun(monkeypatch)
    image = grid()
    result = lens.apply_lens_correction(image, sample_meta(lens_model="Mystery Prime 85mm"))
    assert result.image is image
    assert result.hint is not None
    assert result.hint.startswith("lens not in lensfun database: Mystery Prime 85mm")
    assert "lensfun-update-data" in result.hint and "lens_profiles" in result.hint
    assert result.profile is None


def test_the_profile_that_was_used_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    """The report has to say which profile was used (#13)."""
    install_lensfun(monkeypatch)
    result = lens.apply_lens_correction(grid(), sample_meta())
    assert result.hint is None and result.profile == "Example Zoom 18-55mm"


def test_unknown_camera_gives_a_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    install_lensfun(monkeypatch)
    result = lens.apply_lens_correction(grid(), sample_meta(model="ZZ-9"))
    assert result.hint == "camera not in lensfun database: EXAMPLE ZZ-9"


# ------------------------------------------------------- a lens that is not in the database
def test_a_lens_of_a_newer_version_uses_the_profile_of_the_older_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The II of a lens that is only in the database as I is corrected with the profile of I."""
    install_lensfun(monkeypatch, lenses=("E PZ 16-50mm F3.5-5.6 OSS",))
    result = lens.apply_lens_correction(
        grid(), sample_meta(lens_model="E PZ 16-50mm F3.5-5.6 OSS II")
    )
    assert result.profile == "E PZ 16-50mm F3.5-5.6 OSS"
    assert result.approximate
    assert result.hint is not None and "close model" in result.hint


def test_the_profile_of_a_close_model_is_not_used_when_the_lens_is_known(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_lensfun(
        monkeypatch, lenses=("E PZ 16-50mm F3.5-5.6 OSS", "E PZ 16-50mm F3.5-5.6 OSS II")
    )
    result = lens.apply_lens_correction(
        grid(), sample_meta(lens_model="E PZ 16-50mm F3.5-5.6 OSS II")
    )
    assert result.profile == "E PZ 16-50mm F3.5-5.6 OSS II"
    assert not result.approximate and result.hint is None


def test_the_configuration_can_name_the_profile_of_a_lens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_lensfun(monkeypatch, lenses=("Example Zoom 18-55mm",))
    overrides = {"e pz 16-50mm f3.5-5.6 oss ii": "Example Zoom 18-55mm"}
    result = lens.apply_lens_correction(
        grid(),
        sample_meta(lens_model="E PZ 16-50mm F3.5-5.6 OSS II"),
        overrides=overrides,
    )
    assert result.profile == "Example Zoom 18-55mm"
    assert not result.approximate
    assert result.hint is not None and "named in the configuration" in result.hint


def test_a_profile_of_the_configuration_that_is_not_in_the_database_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_lensfun(monkeypatch, lenses=("Example Zoom 18-55mm",))
    overrides = {"E PZ 16-50mm F3.5-5.6 OSS II": "No Such Profile"}
    result = lens.apply_lens_correction(
        grid(),
        sample_meta(lens_model="E PZ 16-50mm F3.5-5.6 OSS II"),
        overrides=overrides,
    )
    assert result.profile is None
    assert result.hint is not None and "No Such Profile" in result.hint


def test_a_lens_without_a_version_is_not_looked_up_again(monkeypatch: pytest.MonkeyPatch) -> None:
    database = install_lensfun(monkeypatch)
    lens.apply_lens_correction(grid(), sample_meta(lens_model="Mystery Prime 85mm"))
    assert database.lens_queries == [("Mystery Prime 85mm", False)]


def test_the_maker_in_front_of_the_name_is_used_as_the_maker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A profile named in the configuration may carry the maker in front of its name."""
    install_lensfun(monkeypatch, lenses=("E PZ 16-50mm F3.5-5.6 OSS",))
    overrides = {"E PZ 16-50mm F3.5-5.6 OSS II": "Sony E PZ 16-50mm F3.5-5.6 OSS"}
    result = lens.apply_lens_correction(
        grid(),
        sample_meta(lens_model="E PZ 16-50mm F3.5-5.6 OSS II"),
        overrides=overrides,
    )
    assert result.profile == "E PZ 16-50mm F3.5-5.6 OSS"


def test_camera_model_with_a_suffix_finds_the_base_model(monkeypatch: pytest.MonkeyPatch) -> None:
    database = install_lensfun(monkeypatch)
    database.cameras = ("EX-2000", "EX-100")  # the right one is not listed first
    result = lens.apply_lens_correction(grid(), sample_meta(model="EX-100A"))
    assert result.hint is None and FakeModifier.instances


def test_loose_camera_match_must_be_related_to_the_name(monkeypatch: pytest.MonkeyPatch) -> None:
    database = install_lensfun(monkeypatch)
    database.cameras = ("OTHER-1", "THING-2")
    result = lens.apply_lens_correction(grid(), sample_meta(model="EX-100A"))
    assert result.hint == "camera not in lensfun database: EXAMPLE EX-100A"


@pytest.mark.parametrize(
    ("wanted", "known", "expected"),
    [
        ("EX", ("EX-100A",), None),  # a shorter name never matches a longer one
        ("EX-1", ("EX-100",), None),
        ("EX-1000", ("EX-100",), None),  # a digit is not a harmless suffix
        ("EX-100ABC", ("EX-100",), None),  # more than two letters
        ("EX-100AB", ("EX-100",), "EX-100"),
        ("EX-100A", ("EX-1", "EX-100", "EX"), "EX-100"),  # the longest candidate wins
        ("EX-100A", ("EX-100A",), "EX-100A"),
    ],
)
def test_camera_fuzzy_match_rules(
    monkeypatch: pytest.MonkeyPatch, wanted: str, known: tuple[str, ...], expected: str | None
) -> None:
    database = install_lensfun(monkeypatch)
    database.cameras = known
    camera = lens._find_camera(database, "EXAMPLE", wanted)
    assert (camera.model if camera else None) == expected


def test_a_failing_database_is_remembered(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    class Broken:
        def Database(self) -> Any:
            calls["n"] += 1
            raise RuntimeError("corrupt database")

    lens.clear_database()
    monkeypatch.setattr(lens, "_lensfun", lambda: Broken())
    for _ in range(3):
        result = lens.apply_lens_correction(grid(), sample_meta())
        assert result.hint is not None and "corrupt database" in result.hint
    assert calls["n"] == 1


def test_real_lensfun_database_with_common_gear(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guards against API drift in lensfunpy: a Canon body and a Canon zoom of the bundled DB."""
    import fractions

    # the test needs the real library; on a machine where it cannot be loaded (a missing
    # system library, for example) the test is skipped instead of failing
    lensfunpy = pytest.importorskip("lensfunpy", exc_type=ImportError)

    lens.clear_database()
    monkeypatch.setattr(lens, "_lensfun", lambda: lensfunpy)
    meta = sample_meta(
        make="Canon",
        model="Canon EOS 5D Mark III",
        lens_model="Canon EF 24-70mm f/2.8L II USM",
        focal_length=fractions.Fraction(24),
        f_number=fractions.Fraction(4),
    )
    image = np.full((200, 300, 3), 0.5, dtype=np.float32)
    result = lens.apply_lens_correction(image, meta)
    assert result.hint is None and result.image.shape == image.shape
    assert result.image.dtype == np.float32 and np.isfinite(result.image).all()
    assert result.image.min() >= 0
    unknown = lens.apply_lens_correction(
        image,
        sample_meta(make="Canon", model="Canon EOS 5D Mark III", lens_model="No Such Lens 1mm"),
    )
    assert unknown.hint is not None
    assert unknown.hint.startswith("lens not in lensfun database: No Such Lens 1mm")
    lens.clear_database()


def test_missing_lens_name_or_focal_length(monkeypatch: pytest.MonkeyPatch) -> None:
    install_lensfun(monkeypatch)
    no_lens = lens.apply_lens_correction(grid(), sample_meta(lens_model=None))
    assert no_lens.hint is not None and "lens" in no_lens.hint
    no_focal = lens.apply_lens_correction(grid(), sample_meta(focal_length=None))
    assert no_focal.hint is not None and "focal length" in no_focal.hint


def test_missing_f_number_falls_back_to_a_default(monkeypatch: pytest.MonkeyPatch) -> None:
    install_lensfun(monkeypatch)
    lens.apply_lens_correction(grid(), sample_meta(f_number=None))
    assert FakeModifier.instances[-1].init_args["aperture"] == lens.DEFAULT_APERTURE


def test_lenses_are_never_matched_loosely(monkeypatch: pytest.MonkeyPatch) -> None:
    database = install_lensfun(monkeypatch)
    lens.apply_lens_correction(grid(), sample_meta(lens_model="Mystery"))
    assert database.lens_queries == [("Mystery", False)]


def test_modifier_is_configured_for_float_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    install_lensfun(monkeypatch)
    lens.apply_lens_correction(grid(), sample_meta())
    modifier = FakeModifier.instances[-1]
    args = modifier.init_args
    assert args["focal"] == 18.0 and args["aperture"] == 3.5
    assert args["pixel_format"] is np.float32
    assert (modifier.width, modifier.height) == (160, 120) and modifier.crop == 1.5


def test_large_images_are_processed_in_strips(monkeypatch: pytest.MonkeyPatch) -> None:
    install_lensfun(monkeypatch)
    monkeypatch.setattr(lens, "MAX_STRIP_PIXELS", 160 * 7)
    distorted = distort(grid())
    striped = lens.apply_lens_correction(distorted, sample_meta())
    modifier = FakeModifier.instances[-1]
    assert len(modifier.strips) == 18 and sum(s[3] for s in modifier.strips) == 120
    monkeypatch.setattr(lens, "MAX_STRIP_PIXELS", 10**9)
    whole = lens.apply_lens_correction(distorted, sample_meta())
    assert np.allclose(striped.image, whole.image, atol=1e-5)


def test_missing_calibration_data_gives_a_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    install_lensfun(monkeypatch)
    FakeModifier.distortion = FakeModifier.vignetting = False
    image = grid()
    result = lens.apply_lens_correction(image, sample_meta())
    assert result.image is image and result.hint is not None and "calibration" in result.hint


def test_missing_package_gives_a_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing() -> object:
        raise ImportError("no lensfunpy")

    lens.clear_database()
    monkeypatch.setattr(lens, "_lensfun", missing)
    image = grid()
    result = lens.apply_lens_correction(image, sample_meta())
    assert result.image is image and result.hint is not None and "lensfunpy" in result.hint


def test_the_database_is_loaded_once(monkeypatch: pytest.MonkeyPatch) -> None:
    database = install_lensfun(monkeypatch)
    loaded = {"n": 0}
    original = database.__class__.__init__

    class CountingLensfun(FakeLensfun):
        def Database(self) -> Any:
            loaded["n"] += 1
            return super().Database()

    monkeypatch.setattr(lens, "_lensfun", lambda: CountingLensfun(database))
    assert original is not None
    for _ in range(3):
        lens.apply_lens_correction(grid(), sample_meta())
    assert loaded["n"] == 1


@pytest.mark.parametrize("width", [160, 6000, 11_000, 40_000])
def test_strips_hold_a_bounded_number_of_pixels(width: int) -> None:
    rows = lens.strip_rows(width)
    assert rows >= 1
    assert rows * width <= max(lens.MAX_STRIP_PIXELS, width)
    assert lens.strip_rows(width * 2) <= rows


def _vignetted(width: int = 80, height: int = 60) -> np.ndarray:  # type: ignore[type-arg]
    from tests.lens_fakes import VIGNETTE, radius2

    ys, xs = np.mgrid[0:height, 0:width]
    falloff = (1 - VIGNETTE * radius2(xs, ys, width, height)).astype(np.float32)
    return (0.5 * falloff)[:, :, None].repeat(3, axis=2).astype(np.float32)


def _corner_gain(strength: float | None, monkeypatch: pytest.MonkeyPatch) -> float:
    install_lensfun(monkeypatch)
    FakeModifier.distortion = False
    image = _vignetted()
    if strength is None:
        result = lens.apply_lens_correction(image, sample_meta())
    else:
        result = lens.apply_lens_correction(image, sample_meta(), vignetting=strength)
    return float(result.image[0, 0, 0] / image[0, 0, 0])


def test_vignetting_strength_zero_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    install_lensfun(monkeypatch)
    FakeModifier.distortion = False
    image = _vignetted()
    result = lens.apply_lens_correction(image, sample_meta(), vignetting=0.0)
    assert result.hint is None
    assert np.allclose(result.image, image, atol=1e-6)


def test_vignetting_strength_one_is_the_full_correction(monkeypatch: pytest.MonkeyPatch) -> None:
    full = _corner_gain(None, monkeypatch)
    assert full > 1.2
    assert _corner_gain(1.0, monkeypatch) == pytest.approx(full)


def test_vignetting_strength_half_is_halfway_in_linear_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full = _corner_gain(None, monkeypatch)
    assert _corner_gain(0.5, monkeypatch) == pytest.approx(1 + 0.5 * (full - 1), rel=1e-4)


def test_vignetting_strength_keeps_distortion_correction(monkeypatch: pytest.MonkeyPatch) -> None:
    install_lensfun(monkeypatch)
    FakeModifier.vignetting = False
    straight = grid()
    distorted = distort(straight)
    result = lens.apply_lens_correction(distorted, sample_meta(), vignetting=0.0)
    inner = (slice(35, -35), slice(45, -45))
    assert (
        np.abs(result.image - straight)[inner].mean() < np.abs(distorted - straight)[inner].mean()
    )

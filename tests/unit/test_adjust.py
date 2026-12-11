"""The `adjust` tool: deterministic global adjustments in linear light and OkLCh."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab.tools.adjust import (
    PARAMETERS,
    AdjustParams,
    AdjustTool,
    adjust_image,
    measure_cast,
    oklch_chroma,
)
from nightlab.tools.colour import srgb_decode
from nightlab.tools.imageio import read_icc_profile, read_image, write_jpeg, write_tiff16
from tests.conftest import srgb_profile_bytes

RNG = np.random.default_rng(7)


def patch(*bgr: float) -> Any:
    """A 4x4 image of one sRGB-encoded BGR colour."""
    return np.full((4, 4, 3), bgr, dtype=np.float32)


def gray(level: float) -> Any:
    return patch(level, level, level)


def ramp() -> Any:
    levels = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    return np.repeat(levels[None, :, None], 3, axis=2)


def noisy() -> Any:
    return RNG.random((16, 24, 3), dtype=np.float32)


def px(image: Any) -> Any:
    return image[0, 0]


def luma(image: Any) -> float:
    b, g, r = (float(v) for v in px(image))
    return 0.0722 * b + 0.7152 * g + 0.2126 * r


def lin(image: Any) -> Any:
    return srgb_decode(image)


# --------------------------------------------------------------------- identity
def test_zero_parameters_are_the_identity() -> None:
    image = noisy()
    out = adjust_image(image, AdjustParams())
    assert np.abs(out - image).max() < 2e-5


def test_parameter_table_lists_every_control() -> None:
    assert set(PARAMETERS) == {
        "exposure_ev",
        "temperature",
        "tint",
        "contrast",
        "highlights",
        "shadows",
        "whites",
        "blacks",
        "saturation",
        "vibrance",
    }
    assert PARAMETERS["exposure_ev"] == (-2.0, 2.0)
    assert all(PARAMETERS[k] == (-1.0, 1.0) for k in PARAMETERS if k != "exposure_ev")


# --------------------------------------------------------------------- exposure
@pytest.mark.parametrize("ev", [-1.5, -0.5, 0.5, 1.0])
def test_exposure_is_a_linear_light_gain(ev: float) -> None:
    image = gray(0.2) * np.array([1.0, 0.8, 0.6], dtype=np.float32)  # darkish colour, no clip
    out = adjust_image(image, AdjustParams(exposure_ev=ev))
    expected = lin(image) * 2.0**ev
    assert np.abs(lin(out) - expected).max() < 2e-4 * max(1.0, 2.0**ev)


def test_exposure_is_monotonic_and_directional() -> None:
    base = gray(0.4)
    levels = [luma(adjust_image(base, AdjustParams(exposure_ev=ev))) for ev in (-2, -1, 0, 1, 2)]
    assert levels == sorted(levels) and levels[0] < levels[2] < levels[-1]


def test_exposure_does_not_shift_hue_when_it_clips() -> None:
    image = patch(0.2, 0.5, 0.9)  # BGR: reddish
    out = adjust_image(image, AdjustParams(exposure_ev=2.0))
    b, g, r = (float(v) for v in px(out))
    assert max(b, g, r) <= 1.0 + 1e-6
    ratio_before = float(lin(image)[0, 0, 1] / lin(image)[0, 0, 2])
    ratio_after = float(lin(out)[0, 0, 1] / lin(out)[0, 0, 2])
    assert ratio_after == pytest.approx(ratio_before, rel=0.02)


# ------------------------------------------------------------------ white balance
def test_warm_temperature_raises_red_over_blue() -> None:
    before = px(gray(0.5))
    warm = px(adjust_image(gray(0.5), AdjustParams(temperature=0.6)))
    cool = px(adjust_image(gray(0.5), AdjustParams(temperature=-0.6)))
    assert warm[2] > before[2] > cool[2]  # red channel
    assert warm[0] < before[0] < cool[0]  # blue channel
    assert warm[2] / warm[0] > 1.0 > cool[2] / cool[0]


def test_tint_moves_green_against_magenta() -> None:
    magenta = px(adjust_image(gray(0.5), AdjustParams(tint=0.6)))
    green = px(adjust_image(gray(0.5), AdjustParams(tint=-0.6)))
    assert magenta[1] < 0.5 < green[1]


@pytest.mark.parametrize("params", [{"temperature": 0.8}, {"temperature": -0.8}, {"tint": 0.8}])
def test_white_balance_keeps_the_brightness(params: dict[str, float]) -> None:
    out = adjust_image(gray(0.5), AdjustParams(**params))
    assert luma(out) == pytest.approx(0.5, abs=0.012)


def test_the_measured_cast_neutralises_the_white_balance() -> None:
    assert measure_cast(gray(0.5)) == pytest.approx((0.0, 0.0), abs=0.01)
    warm = adjust_image(gray(0.5), AdjustParams(temperature=0.3))
    temperature, tint = measure_cast(warm)
    assert temperature == pytest.approx(-0.3, abs=0.01) and tint == pytest.approx(0.0, abs=0.01)
    # the measured cast is what neutralises the photo
    neutral = adjust_image(warm, AdjustParams(temperature=temperature))
    assert measure_cast(neutral)[0] == pytest.approx(0.0, abs=0.01)


def test_the_measured_cast_follows_the_tint() -> None:
    magenta = adjust_image(gray(0.5), AdjustParams(tint=0.3))
    temperature, tint = measure_cast(magenta)
    assert tint == pytest.approx(-0.3, abs=0.01) and temperature == pytest.approx(0.0, abs=0.01)


def test_a_dark_photo_without_a_white_patch_is_measured_too() -> None:
    dark = np.full((20, 20, 3), 0.08, dtype=np.float32)
    dark[0, 0] = (0.5, 0.1, 0.1)  # a red spot, too small to be a white patch
    temperature, _ = measure_cast(dark)
    assert -0.6 <= temperature <= 0.6


# --------------------------------------------------------------------- tone ranges
def test_highlights_only_move_the_bright_tones() -> None:
    down = AdjustParams(highlights=-1.0)
    assert luma(adjust_image(gray(0.9), down)) < 0.9 - 0.06
    assert abs(luma(adjust_image(gray(0.2), down)) - 0.2) < 0.005
    up = AdjustParams(highlights=1.0)
    assert luma(adjust_image(gray(0.7), up)) > 0.7 + 0.02
    assert abs(luma(adjust_image(gray(0.2), up)) - 0.2) < 0.005


def test_shadows_only_move_the_dark_tones() -> None:
    up = AdjustParams(shadows=1.0)
    assert luma(adjust_image(gray(0.15), up)) > 0.15 + 0.05
    assert abs(luma(adjust_image(gray(0.85), up)) - 0.85) < 0.005
    down = AdjustParams(shadows=-1.0)
    assert luma(adjust_image(gray(0.25), down)) < 0.25 - 0.02


def test_whites_and_blacks_act_at_the_ends() -> None:
    assert luma(adjust_image(gray(0.9), AdjustParams(whites=-1.0))) < 0.9 - 0.03
    assert abs(luma(adjust_image(gray(0.3), AdjustParams(whites=-1.0))) - 0.3) < 0.005
    assert luma(adjust_image(gray(0.04), AdjustParams(blacks=1.0))) > 0.04 + 0.02
    assert abs(luma(adjust_image(gray(0.6), AdjustParams(blacks=1.0))) - 0.6) < 0.005


def test_contrast_pivots_around_mid_grey() -> None:
    more = AdjustParams(contrast=0.8)
    assert luma(adjust_image(gray(0.25), more)) < 0.25
    assert luma(adjust_image(gray(0.75), more)) > 0.75
    assert abs(luma(adjust_image(gray(0.5), more)) - 0.5) < 0.01
    less = AdjustParams(contrast=-0.8)
    assert luma(adjust_image(gray(0.25), less)) > 0.25
    assert luma(adjust_image(gray(0.75), less)) < 0.75


@pytest.mark.parametrize("name", ["contrast", "highlights", "shadows", "whites", "blacks"])
@pytest.mark.parametrize("value", [-1.0, -0.5, 0.5, 1.0])
def test_tone_controls_keep_a_grey_ramp_monotonic(name: str, value: float) -> None:
    out = adjust_image(ramp(), AdjustParams(**{name: value}))
    levels = out[0, :, 1]
    assert (np.diff(levels) >= -1e-6).all()
    assert levels[0] >= -1e-6 and levels[-1] <= 1.0 + 1e-6


def test_tone_controls_keep_hue() -> None:
    image = patch(0.2, 0.5, 0.8)
    out = adjust_image(image, AdjustParams(shadows=0.8, highlights=-0.8))
    before = lin(image)[0, 0]
    after = lin(out)[0, 0]
    assert (after[1] / after[2]) == pytest.approx(before[1] / before[2], rel=0.02)


# ------------------------------------------------------------------------- colour
def test_saturation_scales_the_chroma() -> None:
    image = patch(0.3, 0.5, 0.7)
    base = oklch_chroma(image)
    assert oklch_chroma(adjust_image(image, AdjustParams(saturation=0.5))) > base * 1.3
    assert oklch_chroma(adjust_image(image, AdjustParams(saturation=-0.5))) < base * 0.7
    grey = px(adjust_image(image, AdjustParams(saturation=-1.0)))
    assert float(grey.max() - grey.min()) < 0.01


def test_vibrance_helps_the_muted_colours_more() -> None:
    muted = patch(0.45, 0.5, 0.55)
    vivid = patch(0.05, 0.3, 0.95)
    params = AdjustParams(vibrance=0.8)
    muted_gain = oklch_chroma(adjust_image(muted, params)) / oklch_chroma(muted)
    vivid_gain = oklch_chroma(adjust_image(vivid, params)) / oklch_chroma(vivid)
    assert muted_gain > 1.2 and muted_gain > vivid_gain


@pytest.mark.parametrize("params", [{"saturation": 1.0}, {"vibrance": 1.0}, {"saturation": -1.0}])
def test_greys_stay_neutral(params: dict[str, float]) -> None:
    out = adjust_image(ramp(), AdjustParams(**params))
    assert np.abs(out[:, :, 0] - out[:, :, 2]).max() < 1e-3


def test_colour_scaling_does_not_change_the_lightness() -> None:
    image = patch(0.3, 0.5, 0.7)
    out = adjust_image(image, AdjustParams(saturation=0.6))
    assert luma(out) == pytest.approx(luma(image), abs=0.05)


# ---------------------------------------------------------------------- robustness
def test_extreme_parameters_never_produce_nan_or_out_of_range_values() -> None:
    image = np.concatenate(
        [noisy(), np.zeros((2, 24, 3), np.float32), np.ones((2, 24, 3), np.float32)]
    )
    for _ in range(25):
        values = {
            name: float(RNG.choice([low, high, 0.0, RNG.uniform(low, high)]))
            for name, (low, high) in PARAMETERS.items()
        }
        out = adjust_image(image, AdjustParams(**values))
        assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0 + 1e-6
        assert out.dtype == np.float32


def test_strips_give_the_same_result_as_one_pass() -> None:
    image = noisy()
    params = AdjustParams(exposure_ev=0.4, temperature=0.2, contrast=0.3, saturation=0.2)
    whole = adjust_image(image, params)
    strips = adjust_image(image, params, strip_pixels=50)
    assert np.array_equal(whole, strips)


def test_input_is_not_modified() -> None:
    image = noisy()
    copy = image.copy()
    adjust_image(image, AdjustParams(exposure_ev=1.0))
    assert np.array_equal(image, copy)


# ------------------------------------------------------------------------- the tool
def make_tiff(path: Path, level: int = 20000) -> Path:
    image = np.full((12, 16, 3), level, dtype=np.uint16)
    write_tiff16(path, image, srgb_profile_bytes())
    return path


def test_tool_metadata() -> None:
    tool = AdjustTool()
    assert tool.name == "adjust" and tool.accepts == frozenset({"tiff", "jpeg"})
    assert tool.produces is None
    assert {"develop", "local", "style"} <= tool.steps


def test_tool_keeps_16_bit_and_the_profile(tmp_path: Path, ctx_factory: Any) -> None:
    source = make_tiff(tmp_path / "A.tif")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = AdjustTool().run(source, out_dir, ctx_factory({"exposure_ev": 0.5}))
    assert result.parent == out_dir and result.suffix == ".tif"
    image = read_image(result)
    assert image.dtype == np.uint16 and image.shape == (12, 16, 3)
    assert image.mean() > 20000
    assert read_icc_profile(result) == srgb_profile_bytes()


def test_tool_handles_jpeg(tmp_path: Path, ctx_factory: Any) -> None:
    source = tmp_path / "A.jpg"
    write_jpeg(source, np.full((12, 16, 3), 100, dtype=np.uint8), 95)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = AdjustTool().run(source, out_dir, ctx_factory({"exposure_ev": -1.0}, kind="jpeg"))
    assert result.suffix == ".jpg" and read_image(result).mean() < 100


def test_zero_options_copy_the_file_unchanged(tmp_path: Path, ctx_factory: Any) -> None:
    source = make_tiff(tmp_path / "A.tif")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = AdjustTool().run(source, out_dir, ctx_factory({}))
    assert result.read_bytes() == source.read_bytes()


def test_tool_reports_only_the_applied_parameters(tmp_path: Path, ctx_factory: Any) -> None:
    source = make_tiff(tmp_path / "A.tif")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    ctx = ctx_factory({"exposure_ev": 0.5, "contrast": 0.0, "saturation": -0.2})
    AdjustTool().run(source, out_dir, ctx)
    assert ctx.applied == {"exposure_ev": 0.5, "saturation": -0.2}


@pytest.mark.parametrize(
    "options, message",
    [
        ({"nope": 1}, "unknown option 'nope'"),
        ({"exposure_ev": 2.5}, "exposure_ev"),
        ({"exposure_ev": -2.01}, "exposure_ev"),
        ({"contrast": 1.5}, "contrast"),
        ({"saturation": "high"}, "saturation"),
        ({"tint": True}, "tint"),
        ({"vibrance": float("nan")}, "vibrance"),
    ],
)
def test_option_validation(options: dict[str, Any], message: str) -> None:
    errors = AdjustTool().validate_options(options)
    assert any(message in error for error in errors), errors


def test_valid_options_pass() -> None:
    assert AdjustTool().validate_options({k: 0 for k in PARAMETERS}) == []
    assert AdjustTool().validate_options({"exposure_ev": -2, "contrast": 1}) == []

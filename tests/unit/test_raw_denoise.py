"""AI raw denoise maths: packing, tiling, gain matching and re-mosaicing (fake models)."""

import re
import tracemalloc
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from nightlab.tools import nafnet, rawdenoise
from nightlab.tools.rawdenoise import (
    BayerInfo,
    bayer_info,
    default_strength,
    denoise_bayer,
    denoise_linear,
    resolve_strength,
)
from tests.raw_fakes import (
    BLACK,
    PATTERNS,
    WHITE,
    exact_model,
    info,
    linear_model,
    make_cfa,
    smoothing_model,
    upsampling_model,
)

SMALL = {"tile": 64, "overlap": 8}  # keeps the unit tests fast; the real tile is 512


def assert_same(result: Any, expected: Any, tolerance: int = 1) -> None:
    difference = np.abs(result.astype(np.int32) - expected.astype(np.int32))
    assert difference.max() <= tolerance, (
        difference.max(),
        np.argwhere(difference > tolerance)[:5],
    )


# ---------------------------------------------------------------- the round trip
@pytest.mark.parametrize("pattern", list(PATTERNS))
@pytest.mark.parametrize("size", [(70, 90), (61, 75), (33, 47), (200, 130)])
def test_flat_scene_is_returned_unchanged_for_every_cfa_orientation(
    pattern: str, size: tuple[int, int]
) -> None:
    cfa = make_cfa(*size, name=pattern)
    result = denoise_bayer(cfa, info(pattern), upsampling_model(), 1.0, **SMALL)
    assert result.dtype == np.uint16 and result.shape == cfa.shape
    assert_same(result, cfa)


def test_the_real_tile_size_works_across_several_tiles() -> None:
    cfa = make_cfa(1850, 1830, name="GBRG")
    calls: list[Any] = []
    result = denoise_bayer(cfa, info("GBRG"), upsampling_model(calls=calls), 1.0)
    assert len(calls) == 9  # 3 x 3 tiles of 512 packed pixels (core 448)
    assert all(c.shape == (4, 512, 512) for c in calls)
    assert_same(result, cfa)


def test_a_smooth_gradient_is_reproduced_without_seams() -> None:
    height, width = 300, 340
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base = 0.2 + 0.0008 * xx + 0.0005 * yy  # smooth, the same for every channel
    site_black = np.array(BLACK, dtype=np.float32)[
        ((yy.astype(int) & 1) << 1) | (xx.astype(int) & 1)
    ]
    cfa = np.rint(site_black + base * (WHITE - site_black)).astype(np.uint16)
    result = denoise_bayer(cfa, info("RGGB"), upsampling_model(), 1.0, **SMALL)
    assert_same(result, cfa, tolerance=int(0.0016 * WHITE) + 2)  # nearest-neighbour demosaic error
    row = result[100].astype(np.int32)  # no step anywhere along a row: neighbours stay close
    assert np.abs(np.diff(row[::2])).max() < 0.004 * WHITE


def test_model_output_scale_is_matched_whatever_it_is() -> None:
    cfa = make_cfa(80, 96, name="RGGB")
    for scale in (1e5, 3e-4, -2e4):
        result = denoise_bayer(cfa, info("RGGB"), upsampling_model(scale), 1.0, **SMALL)
        assert_same(result, cfa)


def test_gain_matching_weighs_each_colour_once() -> None:
    """Green has two planes: a plain mean over the four planes would follow the scene colour."""
    cfa = make_cfa(64, 64, name="RGGB", values=(0.1, 0.9, 0.1))  # a very green scene
    result = denoise_bayer(cfa, info("RGGB"), upsampling_model(7.0), 1.0, **SMALL)
    assert_same(result, cfa)


def test_per_site_black_levels_are_used() -> None:
    odd = (500.0, 540.0, 480.0, 600.0)
    cfa = make_cfa(70, 70, name="BGGR", black=odd)
    result = denoise_bayer(cfa, info("BGGR", black=odd), upsampling_model(), 1.0, **SMALL)
    assert_same(result, cfa)


def test_packing_follows_force_rggb_for_every_orientation() -> None:
    values = (0.7, 0.4, 0.2)
    for pattern in PATTERNS:
        calls: list[Any] = []
        cfa = make_cfa(40, 40, name=pattern, values=values)
        denoise_bayer(cfa, info(pattern), upsampling_model(calls=calls), 1.0, **SMALL)
        first = calls[0]
        # channel order R, G1, G2, B whatever the sensor's own order; values are normalised
        for plane, expected in zip(first, (0.7, 0.4, 0.4, 0.2), strict=True):
            assert plane == pytest.approx(expected, abs=2e-4), pattern


def test_the_model_sees_normalised_input_and_black_level_is_removed() -> None:
    calls: list[Any] = []
    cfa = np.full((40, 40), 512, dtype=np.uint16)  # exactly the black level of sites 1 and 2
    denoise_bayer(
        cfa, info("RGGB", black=(512.0,) * 4), upsampling_model(calls=calls), 1.0, **SMALL
    )
    assert np.abs(calls[0]).max() < 1e-6


# --------------------------------------------------------------------- strength
def test_strength_zero_returns_the_input_and_one_the_model() -> None:
    cfa = make_cfa(64, 64, name="RGGB", noise=0.05, seed=3)
    zero = denoise_bayer(cfa, info(), smoothing_model(), 0.0, **SMALL)
    assert np.array_equal(zero, cfa)
    full = denoise_bayer(cfa, info(), smoothing_model(), 1.0, **SMALL)
    clean = make_cfa(64, 64, name="RGGB").astype(np.float32)
    assert np.abs(full - clean).mean() < 0.3 * np.abs(cfa.astype(np.float32) - clean).mean()


def test_strength_blends_between_the_input_and_the_model() -> None:
    cfa = make_cfa(64, 64, name="RGGB", noise=0.04, seed=4)
    full = denoise_bayer(cfa, info(), smoothing_model(), 1.0, **SMALL).astype(np.float32)
    half = denoise_bayer(cfa, info(), smoothing_model(), 0.5, **SMALL).astype(np.float32)
    quarter = denoise_bayer(cfa, info(), smoothing_model(), 0.25, **SMALL).astype(np.float32)
    original = cfa.astype(np.float32)
    assert np.abs(half - (0.5 * full + 0.5 * original)).max() <= 1.0
    assert np.abs(quarter - (0.25 * full + 0.75 * original)).max() <= 1.0


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_strength_outside_zero_to_one_is_clamped(bad: float) -> None:
    cfa = make_cfa(64, 64, noise=0.04)
    clamped = denoise_bayer(cfa, info(), smoothing_model(), min(1.0, max(0.0, bad)), **SMALL)
    assert np.array_equal(denoise_bayer(cfa, info(), smoothing_model(), bad, **SMALL), clamped)


# ---------------------------------------------------------- margins, clipping, size
def test_rows_and_columns_outside_the_working_area_keep_their_values() -> None:
    cfa = make_cfa(61, 75, name="RGGB", noise=0.05)
    result = denoise_bayer(cfa, info(), smoothing_model(), 1.0, **SMALL)
    assert np.array_equal(result[60], np.clip(cfa[60], 0, WHITE))  # the odd last row
    assert np.array_equal(result[:, 74], np.clip(cfa[:, 74], 0, WHITE))  # the odd last column
    assert not np.array_equal(result[:60, :74], cfa[:60, :74])


def test_the_working_area_starts_at_the_red_site() -> None:
    cfa = make_cfa(40, 40, name="BGGR", noise=0.05)  # R is at (1, 1)
    result = denoise_bayer(cfa, info("BGGR"), smoothing_model(), 1.0, **SMALL)
    assert np.array_equal(result[0], cfa[0]) and np.array_equal(result[:, 0], cfa[:, 0])
    assert not np.array_equal(result[1:, 1:], cfa[1:, 1:])


def test_values_are_clipped_to_the_valid_range() -> None:
    cfa = make_cfa(64, 64, name="RGGB", values=(0.99, 0.99, 0.99), noise=0.05)
    cfa[10, 10] = 65535  # beyond the white level
    result = denoise_bayer(cfa, info(), upsampling_model(), 1.0, **SMALL)
    assert result.max() <= WHITE and result.min() >= 0


def test_images_smaller_than_one_block_are_returned_as_they_are() -> None:
    cfa = make_cfa(1, 5)
    assert np.array_equal(denoise_bayer(cfa, info(), upsampling_model(), 1.0, **SMALL), cfa)


def test_the_input_is_not_modified() -> None:
    cfa = make_cfa(64, 64, noise=0.05)
    copy = cfa.copy()
    denoise_bayer(cfa, info(), smoothing_model(), 1.0, **SMALL)
    assert np.array_equal(cfa, copy)


def test_tiles_that_are_too_small_for_the_overlap_are_refused() -> None:
    with pytest.raises(ValueError, match="tile"):
        denoise_bayer(make_cfa(64, 64), info(), upsampling_model(), 1.0, tile=16, overlap=8)


# ----------------------------------------------------------------- linear variant
def test_linear_variant_round_trips_through_rec2020() -> None:
    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[0:90, 0:70].astype(np.float32)
    image = np.stack([0.1 + xx / 200, 0.2 + yy / 300, 0.05 + (xx + yy) / 400], -1).astype(
        np.float32
    )
    image += rng.normal(0, 0.0, image.shape).astype(np.float32)
    result = denoise_linear(image, linear_model(), 1.0, tile=64, overlap=8)
    assert result.dtype == np.float32 and result.shape == image.shape
    assert np.abs(result - image).max() < 1e-4


def test_linear_variant_matches_the_gain_and_blends_by_strength() -> None:
    image = np.full((50, 60, 3), 0.3, dtype=np.float32)
    image[..., 2] = 0.5
    result = denoise_linear(image, linear_model(-40.0), 1.0, tile=64, overlap=8)
    assert np.abs(result - image).max() < 1e-4
    untouched = denoise_linear(image, linear_model(), 0.0, tile=64, overlap=8)
    assert np.array_equal(untouched, image)


def test_linear_variant_never_returns_negative_values() -> None:
    image = np.zeros((40, 40, 3), dtype=np.float32)
    image[:, :20] = 0.4
    result = denoise_linear(image, linear_model(), 1.0, tile=64, overlap=8)
    assert result.min() >= 0.0


# ------------------------------------------------------------------ strength table
def test_default_strength_table_depends_on_the_iso() -> None:
    assert default_strength(100) == 1.0 and default_strength(3200) == 1.0
    assert default_strength(6400) < 1.0 and default_strength(25600) < default_strength(6400)
    assert default_strength(None) == 1.0
    assert default_strength(1600, {800: 0.2, 1600: 0.4, 3200: 0.6}) == 0.4
    assert default_strength(1601, {800: 0.2, 1600: 0.4, 3200: 0.6}) == 0.6
    assert default_strength(50000, {800: 0.2}) == 0.2  # above the table: the last entry


def test_resolve_strength_accepts_a_number_a_table_or_nothing() -> None:
    assert resolve_strength(None, 6400) == default_strength(6400)
    assert resolve_strength(0.4, 6400) == 0.4
    assert resolve_strength({"1600": 1.0, "6400": 0.5}, 3200) == 0.5


# ------------------------------------------------------------------ sensor metadata
class FakeRawMeta:
    def __init__(
        self,
        colors: Any,
        desc: bytes = b"RGBG",
        black: tuple[int, ...] = (512, 513, 514, 515),
        white: int = 16383,
    ) -> None:
        self.raw_colors_visible = np.array(colors, dtype=np.uint8)
        self.color_desc = desc
        self.black_level_per_channel = list(black)
        self.white_level = white
        self.raw_image_visible = np.zeros(self.raw_colors_visible.shape, dtype=np.uint16)


def test_bayer_info_reads_pattern_black_and_white() -> None:
    raw = FakeRawMeta([[0, 1], [3, 2]] * 3)  # R G / G2 B, tall enough
    result = bayer_info(raw)
    assert result == BayerInfo(((0, 1), (1, 2)), (512.0, 513.0, 515.0, 514.0), 16383.0)


def test_bayer_info_maps_any_orientation_and_the_second_green() -> None:
    raw = FakeRawMeta([[2, 3], [1, 0]] * 3)  # B G2 / G R
    result = bayer_info(raw)
    assert result is not None and result.pattern == ((2, 1), (1, 0))
    assert result.black == (514.0, 515.0, 513.0, 512.0)


@pytest.mark.parametrize(
    "colors",
    [
        np.arange(36).reshape(6, 6) % 3,  # X-Trans-like, not a 2x2 repeat
        np.zeros((1, 4)),  # too small to tell
    ],
)
def test_other_sensors_are_not_bayer(colors: Any) -> None:
    assert bayer_info(FakeRawMeta(colors)) is None


def test_non_rgb_colour_filters_are_not_bayer() -> None:
    assert bayer_info(FakeRawMeta([[0, 1], [3, 2]] * 3, desc=b"GMCY")) is None


def test_missing_metadata_is_not_bayer() -> None:
    class Bare:
        pass

    assert bayer_info(Bare()) is None


def test_module_constants_follow_the_model_contract() -> None:
    assert rawdenoise.TILE == 512 and rawdenoise.OVERLAP == 32
    assert rawdenoise.MODELS["nind"].bayer == "model_bayer.onnx"
    assert rawdenoise.MODELS["nind"].linear == "model_linear.onnx"
    assert rawdenoise.MODELS["okeinla"].linear is None


def test_a_raw_that_is_not_flat_takes_the_linear_path() -> None:
    class NotFlat:
        color_desc = b"RGBG"
        black_level_per_channel = (512, 512, 512, 512)
        white_level = 16383

        @property
        def raw_colors_visible(self) -> Any:
            raise RuntimeError("RAW image is not flat")

    assert bayer_info(NotFlat()) is None


def test_a_zero_white_level_is_not_usable() -> None:
    assert bayer_info(FakeRawMeta([[0, 1], [3, 2]] * 3, white=0)) is None


# ------------------------------------------------- regression: detail must survive the chain
def detailed_cfa(name: str, height: int = 120, width: int = 140) -> Any:
    """A CFA with detail at sensor resolution: every site has its own random level."""
    rng = np.random.default_rng(11)
    plain = make_cfa(height, width, name=name, values=(0.5, 0.5, 0.5))
    jitter = rng.integers(-800, 800, plain.shape)
    return np.clip(plain.astype(np.int32) + jitter, 600, 16000).astype(np.uint16)


@pytest.mark.parametrize("pattern", list(PATTERNS))
def test_per_pixel_detail_survives_pack_tile_model_unpack_and_remosaic(pattern: str) -> None:
    """The model is a perfect demosaicer, so the result must be the input itself: a half-pixel
    shift, a swapped plane or a wrong output channel would blur or scramble the detail."""
    cfa = detailed_cfa(pattern)
    result = denoise_bayer(cfa, info(pattern), exact_model(), 1.0, **SMALL, recovery=0.0)
    assert_same(result, cfa, tolerance=2)
    original = cfa.astype(np.float64)
    for row in range(2):
        for col in range(2):
            site = (slice(row, None, 2), slice(col, None, 2))
            kept = np.abs(np.diff(result[site].astype(np.float64), axis=1)).mean()
            assert kept > 0.97 * np.abs(np.diff(original[site], axis=1)).mean()


def test_checkerboard_at_sensor_resolution_is_kept() -> None:
    cfa = np.full((100, 110), 3000, dtype=np.uint16)
    cfa[::2, ::2] = 9000
    cfa[1::2, 1::2] = 9000
    result = denoise_bayer(cfa, info("RGGB"), exact_model(), 1.0, **SMALL, recovery=0.0)
    assert_same(result, cfa, tolerance=2)


def structured(noise: float) -> Any:
    """A step edge at column 70 plus noise."""
    values = np.zeros((120, 140), dtype=np.float32)
    cfa = np.empty((120, 140), dtype=np.uint16)
    rng = np.random.default_rng(5)
    left = make_cfa(120, 140, name="RGGB", values=(0.2, 0.2, 0.2)).astype(np.float32)
    right = make_cfa(120, 140, name="RGGB", values=(0.6, 0.6, 0.6)).astype(np.float32)
    values[:, :70], values[:, 70:] = left[:, :70], right[:, 70:]
    values += rng.normal(0, noise * WHITE, values.shape).astype(np.float32)
    cfa[...] = np.clip(values, 0, WHITE).astype(np.uint16)
    return cfa


def test_detail_recovery_keeps_edges_and_still_removes_flat_noise() -> None:
    from tests.raw_fakes import blurring_model

    cfa = structured(0.01)
    plain = denoise_bayer(cfa, info(), blurring_model(), 1.0, **SMALL, recovery=0.0)
    recovered = denoise_bayer(cfa, info(), blurring_model(), 1.0, **SMALL, recovery=1.0)

    def edge(image: Any) -> float:
        a = image.astype(np.float64)
        return float(a[20:100, 74:80:2].mean() - a[20:100, 60:66:2].mean())

    def flat_noise(image: Any) -> float:
        return float(image[20:100, 5:40:2].astype(np.float64).std())

    assert edge(recovered) >= edge(plain)
    assert flat_noise(recovered) < 0.5 * flat_noise(cfa)  # flat areas stay denoised
    # fine detail of the edge region comes back: the step is as steep as in the input
    step = lambda a: np.abs(np.diff(a[20:100, 66:76:2].astype(np.float64), axis=1)).max()  # noqa: E731
    assert step(recovered) > 0.7 * step(cfa) > step(plain)


# ------------------------------------------------------------------- gain stability
def test_a_black_tile_is_not_inverted_or_blown_up() -> None:
    rng = np.random.default_rng(1)
    cfa = np.clip(512 + rng.normal(0, 6, (80, 90)), 0, 16383).astype(np.uint16)
    for scale in (1.0, -3.0, 40.0):
        result = denoise_bayer(
            cfa, info("RGGB", black=(512.0,) * 4), upsampling_model(scale), 1.0, **SMALL
        )
        assert np.abs(result.astype(int) - cfa.astype(int)).max() <= 40, scale


def test_a_model_whose_output_is_negative_is_matched_on_normal_tiles() -> None:
    """Okeinla's output has a negative scale: the (negative) gain is right for a healthy tile."""
    cfa = make_cfa(80, 90, name="RGGB", noise=0.02, seed=2)
    result = denoise_bayer(cfa, info(), upsampling_model(-5.0), 1.0, **SMALL, recovery=0.0)
    assert result.mean() == pytest.approx(float(cfa.mean()), rel=0.02)
    assert np.corrcoef(result.ravel(), cfa.ravel())[0, 1] > 0.9  # not inverted


# -------------------------------------------------------------------- non-finite output
def test_non_finite_model_output_is_an_error_never_a_black_image() -> None:
    from nightlab.tools.rawdenoise import ModelOutputError
    from tests.raw_fakes import nan_model

    with pytest.raises(ModelOutputError, match="not finite"):
        denoise_bayer(make_cfa(80, 90), info(), nan_model(), 1.0, **SMALL)
    session = linear_model(float("inf"))
    with pytest.raises(ModelOutputError):
        denoise_linear(np.full((40, 40, 3), 0.3, np.float32), session, 1.0, tile=64, overlap=8)


# ------------------------------------------------------------------ clipped highlights
def test_clipped_sites_keep_their_original_value() -> None:
    cfa = make_cfa(100, 110, name="RGGB", values=(0.5, 0.5, 0.5), noise=0.03, seed=9)
    cfa[40:46, 50:56] = 16383  # a blown-out patch the blurring model would flatten
    from tests.raw_fakes import blurring_model

    smeared = denoise_bayer(cfa, info(), blurring_model(2.0), 1.0, **SMALL, recovery=0.0)
    assert (smeared[40:46, 50:56] == 16383).all()
    assert smeared.min() >= 0 and smeared.max() <= 16383


def test_linear_variant_leaves_black_tiles_alone() -> None:
    black = np.zeros((40, 40, 3), dtype=np.float32)
    assert np.array_equal(denoise_linear(black, linear_model(-7.0), 1.0, tile=64, overlap=8), black)
    grey = np.full((40, 40, 3), 0.3, dtype=np.float32)
    flipped = denoise_linear(grey, linear_model(-7.0), 1.0, tile=64, overlap=8)
    assert np.abs(flipped - grey).max() < 1e-4  # a negative model scale is matched


def packed_planes(value: float) -> Any:
    return np.full((4, 8, 8), value, dtype=np.float32)


def test_gain_matching_accepts_a_negative_model_scale() -> None:
    from nightlab.tools.rawdenoise import _match_gain_bayer

    out = np.full((3, 16, 16), -3000.0, dtype=np.float32)
    assert _match_gain_bayer(packed_planes(0.2), out, (0, 1, 1, 2)).mean() == pytest.approx(0.2)


def test_gain_matching_scales_a_normal_tile() -> None:
    from nightlab.tools.rawdenoise import _match_gain_bayer

    out = np.full((3, 16, 16), 2000.0, dtype=np.float32)
    result = _match_gain_bayer(packed_planes(0.2), out, (0, 1, 1, 2))
    assert result.mean() == pytest.approx(0.2, rel=1e-5)


@pytest.mark.parametrize(
    "input_level, output_level",
    [(0.0001, 2000.0), (-0.01, 2000.0), (0.2, 0.0)],
    ids=["near-black", "negative-input", "zero-output"],
)
def test_degenerate_tiles_are_returned_as_the_upsampled_input(
    input_level: float, output_level: float
) -> None:
    from nightlab.tools.rawdenoise import _match_gain_bayer

    out = np.full((3, 16, 16), output_level, dtype=np.float32)
    result = _match_gain_bayer(packed_planes(input_level), out, (0, 1, 1, 2))
    assert result.shape == (3, 16, 16)
    assert np.allclose(result, input_level)  # nothing scaled, nothing inverted


def peak_bytes_per_pixel(run: Callable[[], Any], pixels: int) -> float:
    tracemalloc.start()
    try:
        run()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / pixels


def test_peak_memory_per_pixel_stays_within_the_documented_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(rawdenoise.TooLargeForModel) as refused:
        rawdenoise.check_ai_size(10_000, 10_000, "big.raw")
    match = re.search(r"about (\d+) bytes of memory per pixel", str(refused.value))
    assert match, str(refused.value)
    budget = int(match.group(1))
    height, width = 600, 800  # small tiles keep the fixed per-tile memory out of the figure
    cfa = make_cfa(height, width, noise=0.02)
    image = np.random.default_rng(0).random((height, width, 3), dtype=np.float32)
    monkeypatch.setattr(nafnet, "TILE", 64)
    monkeypatch.setattr(nafnet, "OVERLAP", 8)
    peaks = {
        "bayer": peak_bytes_per_pixel(
            lambda: denoise_bayer(cfa, info(), smoothing_model(), 1.0, **SMALL), height * width
        ),
        "linear": peak_bytes_per_pixel(
            lambda: denoise_linear(image, linear_model(), 1.0, **SMALL), height * width
        ),
        "nafnet": peak_bytes_per_pixel(
            lambda: nafnet.denoise_rgb(image, linear_model(), 1.0, True), height * width
        ),
    }
    assert max(peaks.values()) <= budget, peaks
    assert budget <= 1.2 * max(peaks.values()), peaks  # and the figure is not far too high

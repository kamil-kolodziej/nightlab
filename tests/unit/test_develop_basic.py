import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab.tools import develop_basic
from nightlab.tools.colour import luminance, saturate, srgb_encode, to_oklab
from nightlab.tools.develop_basic import (
    BasicDevelop,
    auto_exposure,
    denoise_strength,
    tonemap,
)
from nightlab.tools.imageio import read_image
from tests.conftest import gradient_bgr, make_source_jpeg


@pytest.fixture
def fake_decode(monkeypatch: pytest.MonkeyPatch) -> np.ndarray:  # type: ignore[type-arg]
    lin = gradient_bgr(40, 60) * 0.3
    monkeypatch.setattr(develop_basic, "decode_raw", lambda path: lin)
    return lin


def test_output_is_16bit_3ch_tiff_same_size(
    tmp_path: Path,
    fake_decode: np.ndarray,
    ctx_factory: Any,  # type: ignore[type-arg]
) -> None:
    raw = tmp_path / "A.ARW"
    raw.write_bytes(b"x")
    src = make_source_jpeg(tmp_path / "A.JPG", iso=100)
    out = BasicDevelop().run(raw, tmp_path, ctx_factory({}, [src], "raw"))
    assert out.name == "A.tif"
    img = read_image(out)
    assert img.dtype == np.uint16
    assert img.shape == (40, 60, 3)


def test_auto_exposure_darker_means_larger_gain() -> None:
    base = gradient_bgr() * 0.2 + 0.05
    _, gain_bright = auto_exposure(base, 0.11)
    _, gain_dark = auto_exposure(base * 0.25, 0.11)
    assert gain_dark > gain_bright


def test_auto_exposure_hits_target_when_unclamped() -> None:
    img = np.full((10, 10, 3), 0.05, dtype=np.float32)
    out, gain = auto_exposure(img, 0.11)
    assert gain == pytest.approx(0.11 / 0.05, rel=1e-3)
    assert float(np.exp(np.mean(np.log(luminance(out))))) == pytest.approx(0.11, rel=1e-3)


def test_auto_exposure_gain_clamped() -> None:
    black = np.full((8, 8, 3), 1e-5, dtype=np.float32)
    white = np.full((8, 8, 3), 1.0, dtype=np.float32)
    assert auto_exposure(black, 0.11)[1] == 8.0
    assert auto_exposure(white, 0.11)[1] == 0.125


def test_tonemap_and_encode_monotonic_and_bounded() -> None:
    x = np.linspace(0, 20, 500, dtype=np.float32)[None, :, None].repeat(3, axis=2)
    mapped = tonemap(x)
    assert mapped.min() >= 0 and mapped.max() <= 1
    assert np.all(np.diff(mapped[0, :, 0]) >= 0)
    enc = srgb_encode(np.linspace(0, 1, 100, dtype=np.float32))
    assert enc[0] == 0 and enc[-1] == pytest.approx(1.0)
    assert srgb_encode(np.float32(0.5)) == pytest.approx(0.7354, abs=1e-3)


def _aces_per_channel(x: np.ndarray) -> np.ndarray:  # type: ignore[type-arg]
    """The plain Narkowicz ACES fit on each channel: the reference curve of the tests."""
    y = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def _oklch(bgr: np.ndarray) -> tuple[float, float, float]:  # type: ignore[type-arg]
    """(L, C, hue in degrees) of one linear BGR colour."""
    lightness, a, b = (float(v) for v in to_oklab(np.asarray(bgr, dtype=np.float32)[::-1]))
    return lightness, float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)))


#: Saturated scene-linear colours in BGR order, inside the output gamut after the curve.
SKIN_BGR = np.array([0.14, 0.22, 0.45], dtype=np.float32)
GREEN_BGR = np.array([0.08, 0.50, 0.30], dtype=np.float32)


@pytest.mark.parametrize("colour", [SKIN_BGR, GREEN_BGR], ids=["skin", "green"])
def test_tonemap_keeps_the_hue_of_the_input(colour: np.ndarray) -> None:  # type: ignore[type-arg]
    hue = _oklch(colour)[2]
    # the curve alone shifts these colours, so the check below means something
    assert abs(_oklch(_aces_per_channel(colour))[2] - hue) > 3.0
    out = tonemap(colour[None, None, :])
    assert out.dtype == np.float32
    assert _oklch(out[0, 0])[2] == pytest.approx(hue, abs=0.5)


@pytest.mark.parametrize("colour", [SKIN_BGR, GREEN_BGR], ids=["skin", "green"])
def test_tonemap_keeps_the_lightness_and_chroma_of_the_curve(colour: np.ndarray) -> None:  # type: ignore[type-arg]
    lightness, chroma, _ = _oklch(_aces_per_channel(colour))
    out = _oklch(tonemap(colour[None, None, :])[0, 0])
    assert out[0] == pytest.approx(lightness, abs=1e-4)
    assert out[1] == pytest.approx(chroma, abs=1e-4)


def test_tonemap_maps_greys_exactly_as_the_curve() -> None:
    greys = np.linspace(0, 20, 500, dtype=np.float32)[None, :, None].repeat(3, axis=2)
    np.testing.assert_allclose(tonemap(greys), _aces_per_channel(greys), rtol=0, atol=1e-7)


def test_tonemap_is_finite_and_bounded_for_extreme_input() -> None:
    pixels = [[0, 0, 0], [1e4, 1e4, 1e4], [1e4, 0, 0], [0, 0, 1e4], [-1, -1, -1], [-1, 0.5, 2]]
    out = tonemap(np.array([pixels], dtype=np.float32))
    assert np.isfinite(out).all()
    assert out.min() >= 0 and out.max() <= 1
    np.testing.assert_array_equal(out[0, 0], 0)
    np.testing.assert_array_equal(out[0, 4], 0)


def test_saturate_scales_chroma() -> None:
    gray = np.full((2, 2, 3), 0.5, dtype=np.float32)
    assert np.allclose(saturate(gray, 1.08), gray)
    colour = np.array([[[0.2, 0.4, 0.6]]], dtype=np.float32)
    out = saturate(colour, 1.08)
    assert (out[0, 0, 2] - out[0, 0, 0]) > (colour[0, 0, 2] - colour[0, 0, 0])


@pytest.mark.parametrize(
    ("iso", "h"),
    [
        (50, 0),
        (100, 0),
        (400, 0),
        (401, 3),
        (800, 3),
        (801, 4),
        (1600, 4),
        (1601, 6),
        (3200, 6),
        (3201, 8),
        (6400, 8),
        (6401, 10),
        (51200, 10),
        (None, 0),
    ],
)
def test_denoise_strength_table(iso: int | None, h: int) -> None:
    assert denoise_strength(iso) == h


@pytest.mark.parametrize(("iso", "h"), [(200, None), (1600, 4), (12800, 10)])
def test_run_applies_denoise_by_iso(
    iso: int,
    h: int | None,
    tmp_path: Path,
    fake_decode: np.ndarray,  # type: ignore[type-arg]
    ctx_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(
        develop_basic, "denoise_u16", lambda img, strength: calls.append(strength) or img
    )
    raw = tmp_path / "A.ARW"
    raw.write_bytes(b"x")
    src = make_source_jpeg(tmp_path / "A.JPG", iso=iso)
    BasicDevelop().run(raw, tmp_path, ctx_factory({}, [src], "raw"))
    assert calls == ([] if h is None else [h])


def test_unknown_iso_no_denoise_and_warning(
    tmp_path: Path,
    fake_decode: np.ndarray,  # type: ignore[type-arg]
    ctx_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(
        develop_basic, "denoise_u16", lambda img, strength: calls.append(strength) or img
    )
    raw = tmp_path / "A.ARW"
    raw.write_bytes(b"x")
    with caplog.at_level(logging.WARNING):
        BasicDevelop().run(raw, tmp_path, ctx_factory({}, [], "raw"))
    assert calls == []
    assert "ISO unknown" in caplog.text


def test_denoise_u16_reduces_noise_and_keeps_shape() -> None:
    rng = np.random.default_rng(0)
    clean = np.full((64, 64, 3), 30000, dtype=np.int32)
    noisy = np.clip(clean + rng.normal(0, 1500, clean.shape), 0, 65535).astype(np.uint16)
    out = develop_basic.denoise_u16(noisy, 10)
    assert out.shape == noisy.shape and out.dtype == np.uint16
    assert out.astype(np.float32).std() < noisy.astype(np.float32).std()


def test_validate_options() -> None:
    tool = BasicDevelop()
    assert tool.validate_options({}) == []
    assert tool.validate_options({"target_key": 0.2}) == []
    assert tool.validate_options({"target_key": 0.0})
    assert tool.validate_options({"target_key": 1.0})
    assert tool.validate_options({"target_key": "x"})
    assert tool.validate_options({"target_key": True})
    assert any("bogus" in m for m in tool.validate_options({"bogus": 1}))


def test_output_tiff_carries_srgb_profile(
    tmp_path: Path,
    fake_decode: np.ndarray,
    ctx_factory: Any,  # type: ignore[type-arg]
) -> None:
    from nightlab.tools.imageio import read_icc_profile

    raw = tmp_path / "A.ARW"
    raw.write_bytes(b"x")
    out = BasicDevelop().run(raw, tmp_path, ctx_factory({}, [], "raw"))
    assert read_icc_profile(out) is not None


def test_run_recovers_bright_highlights_before_the_curve(
    tmp_path: Path,
    ctx_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # a textured bright patch in a dark scene: the exposure gain takes it far above 1
    rng = np.random.default_rng(1)
    lin = np.full((200, 300, 3), 0.01, dtype=np.float32)
    lin[60:140, 100:200] = 0.4 * np.exp2(rng.uniform(-0.6, 0.6, (20, 25, 1))).repeat(4, 0).repeat(
        4, 1
    )
    monkeypatch.setattr(develop_basic, "decode_raw", lambda path: lin.copy())
    raw = tmp_path / "A.ARW"
    raw.write_bytes(b"x")
    out = BasicDevelop().run(raw, tmp_path, ctx_factory({}, [], "raw"))
    patch = read_image(out)[80:120, 130:170].astype(np.float32) / 65535
    # without the recovery the patch is flat near white (mean luma 0.96, deviation 0.02)
    assert patch.mean() < 0.9
    assert luminance(patch).std() > 0.05

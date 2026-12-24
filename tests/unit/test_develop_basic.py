import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab.tools import develop_basic
from nightlab.tools.colour import luminance, saturate, srgb_encode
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

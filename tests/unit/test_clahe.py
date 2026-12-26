from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from nightlab.tools.imageio import read_image
from nightlab.tools.local_clahe import ClaheTool, apply_clahe
from tests.conftest import make_jpeg_no_exif, make_tiff16


def test_tiff_in_tiff_out_16bit(tmp_path: Path, ctx_factory: Any) -> None:
    src = make_tiff16(tmp_path / "A.tif", 48, 64)
    out_dir = tmp_path / "o"
    out_dir.mkdir()
    out = ClaheTool().run(src, out_dir, ctx_factory({"amount": 1.0}))
    assert out.suffix == ".tif"
    img = read_image(out)
    assert img.dtype == np.uint16 and img.shape == (48, 64, 3)
    assert not np.array_equal(img, read_image(src))


def test_jpeg_in_jpeg_out(tmp_path: Path, ctx_factory: Any) -> None:
    src = make_jpeg_no_exif(tmp_path / "A.jpg", (80, 60), noisy=True)
    out_dir = tmp_path / "o"
    out_dir.mkdir()
    out = ClaheTool().run(src, out_dir, ctx_factory({"amount": 0.5}, kind="jpeg"))
    assert out.suffix == ".jpg"
    img = read_image(out)
    assert img.dtype == np.uint8 and img.shape == (60, 80, 3)


def test_amount_zero_is_identity_tiff(tmp_path: Path, ctx_factory: Any) -> None:
    src = make_tiff16(tmp_path / "A.tif")
    out_dir = tmp_path / "o"
    out_dir.mkdir()
    out = ClaheTool().run(src, out_dir, ctx_factory({"amount": 0}))
    assert np.array_equal(read_image(out), read_image(src))


def test_amount_zero_is_identity_jpeg_within_rounding(tmp_path: Path, ctx_factory: Any) -> None:
    src = make_jpeg_no_exif(tmp_path / "A.jpg", noisy=True)
    out_dir = tmp_path / "o"
    out_dir.mkdir()
    out = ClaheTool().run(src, out_dir, ctx_factory({"amount": 0}, kind="jpeg"))
    diff = np.abs(read_image(out).astype(int) - read_image(src).astype(int))
    assert diff.mean() < 3  # only JPEG re-encoding differences


def test_amount_increases_effect(tmp_path: Path, ctx_factory: Any) -> None:
    src = make_tiff16(tmp_path / "A.tif")
    results = {}
    for amount in (0.2, 1.0):
        d = tmp_path / f"o{amount}"
        d.mkdir()
        out = ClaheTool().run(src, d, ctx_factory({"amount": amount}))
        results[amount] = np.abs(read_image(out).astype(int) - read_image(src).astype(int)).mean()
    assert results[1.0] > results[0.2] > 0


@pytest.mark.parametrize("value", [-0.1, 1.1, "x", True])
def test_amount_validation(value: object) -> None:
    assert ClaheTool().validate_options({"amount": value})


def test_valid_options() -> None:
    assert ClaheTool().validate_options({"amount": 0}) == []
    assert ClaheTool().validate_options({"amount": 1}) == []
    assert ClaheTool().validate_options({"x": 1})


def _smooth_image(height: int, width: int, seed: int = 0) -> Any:
    """Smooth bluish float BGR image: a soft ramp plus low-frequency texture, no sensor noise."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((height, width)).astype(np.float32)
    texture = cv2.GaussianBlur(noise, (0, 0), 60)
    ramp = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None] * np.ones(
        (1, width), np.float32
    )
    variation = 0.03 * (0.7 * texture / texture.std() + 0.7 * ramp)
    base = np.array([0.8, 0.55, 0.3], dtype=np.float32)  # BGR: blue sky-like
    return np.clip(base + variation[..., None], 0.0, 1.0).astype(np.float32)


def _lab_l_std(bgr: Any) -> float:
    return float(cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)[:, :, 0].std())


def _reference_gain_on_8bit_l(bgr: Any) -> float:
    """L std gain of CLAHE (clip 1.5, 8x8 tiles) on a plain 8-bit L channel."""
    eight_bit = np.rint(bgr * 255.0).astype(np.uint8)
    lightness = cv2.cvtColor(eight_bit, cv2.COLOR_BGR2Lab)[:, :, 0]
    equalised = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(lightness)
    return float(equalised.std() / lightness.std())


def test_strength_does_not_depend_on_lab_quantisation() -> None:
    image = _smooth_image(1500, 2000)
    gain = _lab_l_std(apply_clahe(image, 1.0)) / _lab_l_std(image)
    assert gain >= 0.8 * _reference_gain_on_8bit_l(image)


def test_strength_does_not_depend_on_image_size() -> None:
    """The same smooth picture at three resolutions gets about the same contrast gain."""
    picture = _smooth_image(1500, 2000)
    gains = []
    for width, height in ((800, 600), (2000, 1500), (4000, 3000)):
        image = cv2.resize(picture, (width, height), interpolation=cv2.INTER_LINEAR)
        gains.append(_lab_l_std(apply_clahe(image, 1.0)) / _lab_l_std(image))
    assert max(gains) / min(gains) < 1.1


def _textured_image(height: int, width: int, amplitude: float, seed: int, scale: int) -> Any:
    """Multi-scale texture (blurred noise at four scales) plus a little sensor noise, BGR float.

    `scale` shrinks the blur sigmas, so the same picture can be made at a smaller size.
    """
    rng = np.random.default_rng(seed)
    total = np.zeros((height, width), np.float32)
    for sigma, weight in ((4, 1.0), (12, 1.5), (40, 2.5), (120, 3.0)):
        layer = cv2.GaussianBlur(
            rng.standard_normal((height, width)).astype(np.float32), (0, 0), sigma / scale
        )
        total += weight * layer / layer.std()
    total /= total.std()
    base = np.array([0.45, 0.5, 0.5], dtype=np.float32)
    image = base + amplitude * total[..., None]
    image += rng.standard_normal(image.shape).astype(np.float32) * 0.01
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def test_amount_is_at_least_as_strong_as_before_on_textured_pictures(
    tmp_path: Path, ctx_factory: Any
) -> None:
    """Pins the behaviour of the strength factor on synthetic textures, not its calibration.

    The factor is calibrated on real photos (the summed local-contrast gain matches the old
    CLAHE); on these synthetic textures the new effect is 2-5x the old one, never weaker.
    (amplitude, seed, L std gain of the previous implementation at amount 0.5) were measured
    on the same textures at 12 MP (4000x3000, scale 1) with the old code (coarse Lab L, 16-bit
    histogram). The new gain is the same at 1000x750 (scale 4), which is what runs here.
    """
    for amplitude, seed, old_gain in [(0.08, 1, 1.101), (0.15, 2, 1.031), (0.25, 3, 1.008)]:
        image = _textured_image(750, 1000, amplitude, seed, scale=4)
        src = tmp_path / f"A{seed}.tif"
        cv2.imwrite(str(src), np.rint(image * 65535.0).astype(np.uint16))
        out_dir = tmp_path / f"o{seed}"
        out_dir.mkdir()
        out = ClaheTool().run(src, out_dir, ctx_factory({"amount": 0.5}))
        before = read_image(src).astype(np.float32) / 65535.0
        after = read_image(out).astype(np.float32) / 65535.0
        ratio = (_lab_l_std(after) / _lab_l_std(before) - 1.0) / (old_gain - 1.0)
        assert 1.0 <= ratio <= 6.0, (amplitude, ratio)


def test_amount_zero_returns_the_image_unchanged() -> None:
    image = _smooth_image(120, 160)
    assert np.array_equal(apply_clahe(image, 0.0), image)


def test_tiny_amount_leaves_the_image_unchanged() -> None:
    """The Lab round trip must not shift the image on its own (dense L differs from OpenCV's)."""
    image = _smooth_image(120, 160)
    assert np.abs(apply_clahe(image, 1e-6) - image).max() < 1e-4

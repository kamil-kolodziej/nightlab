from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab.tools.imageio import read_image
from nightlab.tools.local_clahe import ClaheTool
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

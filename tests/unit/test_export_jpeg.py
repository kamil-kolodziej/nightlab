import logging
from pathlib import Path
from typing import Any

import pytest
from PIL import ExifTags, Image

from nightlab.tools.export_jpeg import JpegExport
from tests.conftest import make_jpeg_no_exif, make_source_jpeg, make_tiff16


def run_export(
    tmp_path: Path, ctx_factory: Any, src: Path, options: dict[str, object], sources: list[Path]
) -> Path:
    out_dir = tmp_path / f"o{len(list(tmp_path.glob('o*')))}"
    out_dir.mkdir()
    return JpegExport().run(src, out_dir, ctx_factory(options, sources))


def test_tiff_to_valid_jpeg_same_size(tmp_path: Path, ctx_factory: Any) -> None:
    src = make_tiff16(tmp_path / "A.tif", 48, 64)
    out = run_export(tmp_path, ctx_factory, src, {}, [])
    assert out.suffix == ".jpg"
    with Image.open(out) as img:
        img.load()
        assert img.format == "JPEG"
        assert img.size == (64, 48)


def test_quality_changes_size(tmp_path: Path, ctx_factory: Any) -> None:
    src = make_jpeg_no_exif(tmp_path / "A.jpg", (200, 150), noisy=True)
    low = run_export(tmp_path, ctx_factory, src, {"quality": 40}, [])
    high = run_export(tmp_path, ctx_factory, src, {"quality": 95}, [])
    assert high.stat().st_size > low.stat().st_size


def test_exif_copied_and_orientation_reset(tmp_path: Path, ctx_factory: Any) -> None:
    cam = make_source_jpeg(tmp_path / "A.JPG", orientation=6, iso=800)
    src = make_tiff16(tmp_path / "A.tif")
    out = run_export(tmp_path, ctx_factory, src, {}, [cam])
    with Image.open(out) as img:
        exif = img.getexif()
        sub = exif.get_ifd(ExifTags.IFD.Exif)
    assert exif[ExifTags.Base.Make] == "TESTCAM"
    assert exif[ExifTags.Base.Model] == "TC-1"
    assert exif[ExifTags.Base.DateTime] == "2026:01:02 03:04:05"
    assert exif[ExifTags.Base.Orientation] == 1
    assert sub[ExifTags.Base.DateTimeOriginal] == "2026:01:02 03:04:05"
    assert sub[ExifTags.Base.DateTimeDigitized] == "2026:01:02 03:04:06"
    assert sub[ExifTags.Base.ISOSpeedRatings] == 800
    assert float(sub[ExifTags.Base.FNumber]) == pytest.approx(2.8)
    assert float(sub[ExifTags.Base.ExposureTime]) == pytest.approx(1 / 250)
    assert float(sub[ExifTags.Base.FocalLength]) == pytest.approx(30)
    assert float(sub[ExifTags.Base.ExposureBiasValue]) == pytest.approx(-1 / 3)
    assert sub[ExifTags.Base.LensModel] == "Test Lens 50mm"


def test_camera_jpeg_orientation_applied_to_pixels(tmp_path: Path, ctx_factory: Any) -> None:
    cam = make_source_jpeg(tmp_path / "A.JPG", orientation=6, size=(64, 48))
    out = run_export(tmp_path, ctx_factory, cam, {}, [cam])
    with Image.open(out) as img:
        assert img.size == (48, 64)  # rotated upright
        assert img.getexif()[ExifTags.Base.Orientation] == 1


def test_no_metadata_no_exif_and_warning(
    tmp_path: Path, ctx_factory: Any, caplog: pytest.LogCaptureFixture
) -> None:
    src = make_tiff16(tmp_path / "A.tif")
    with caplog.at_level(logging.WARNING):
        out = run_export(tmp_path, ctx_factory, src, {}, [])
    with Image.open(out) as img:
        assert len(img.getexif()) == 0
    assert "without EXIF" in caplog.text


@pytest.mark.parametrize("sharpen", [-0.1, 2.5, "x"])
def test_sharpen_validation(sharpen: object) -> None:
    assert JpegExport().validate_options({"sharpen": sharpen})


@pytest.mark.parametrize("quality", [0, 101, 90.5, "x", True])
def test_quality_validation(quality: object) -> None:
    assert JpegExport().validate_options({"quality": quality})


def test_valid_and_unknown_options() -> None:
    assert JpegExport().validate_options({"quality": 92, "sharpen": 0}) == []
    assert JpegExport().validate_options({"sharpen": 2}) == []
    assert JpegExport().validate_options({"nope": 1})


def test_sharpen_changes_pixels(tmp_path: Path, ctx_factory: Any) -> None:
    src = make_jpeg_no_exif(tmp_path / "A.jpg", (100, 80), noisy=True)
    plain = run_export(tmp_path, ctx_factory, src, {"sharpen": 0, "quality": 100}, [])
    sharp = run_export(tmp_path, ctx_factory, src, {"sharpen": 1.5, "quality": 100}, [])
    assert plain.read_bytes() != sharp.read_bytes()

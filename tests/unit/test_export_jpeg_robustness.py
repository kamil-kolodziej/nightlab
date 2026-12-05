"""JPEG export robustness: noisy images, EXIF/GPS and ICC profiles."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import ExifTags, Image

from nightlab.tools.export_jpeg import JpegExport
from nightlab.tools.imageio import read_image, write_tiff16
from tests.conftest import make_source_jpeg, srgb_profile_bytes


@pytest.mark.parametrize("size", [(600, 400), (2400, 1600)])
def test_export_noisy_image_does_not_crash(tmp_path: Path, ctx_factory: Any, size: Any) -> None:
    rng = np.random.default_rng(3)
    img = np.clip(rng.normal(32768, 5000, (size[1], size[0], 3)), 0, 65535).astype(np.uint16)
    src = tmp_path / "N.tif"
    write_tiff16(src, img)
    out_dir = tmp_path / "o"
    out_dir.mkdir()
    out = JpegExport().run(src, out_dir, ctx_factory({"quality": 92}))
    with Image.open(out) as im:
        im.load()
        assert im.size == size


def test_gps_and_extra_exif_round_trip(tmp_path: Path, ctx_factory: Any) -> None:
    cam = make_source_jpeg(tmp_path / "A.JPG", orientation=1, rich=True)
    out_dir = tmp_path / "o"
    out_dir.mkdir()
    out = JpegExport().run(cam, out_dir, ctx_factory({}, [cam], "jpeg"))
    with Image.open(out) as img:
        exif = img.getexif()
        sub = exif.get_ifd(ExifTags.IFD.Exif)
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    assert exif[ExifTags.Base.Artist] == "Jane Doe"
    assert exif[ExifTags.Base.Copyright] == "(c) Jane Doe"
    assert sub[ExifTags.Base.OffsetTimeDigitized] == "+01:00"
    assert sub[ExifTags.Base.Flash] == 16
    assert sub[ExifTags.Base.WhiteBalance] == 1
    assert sub[ExifTags.Base.ExposureProgram] == 2
    assert sub[ExifTags.Base.MeteringMode] == 5
    assert gps[ExifTags.GPS.GPSLatitudeRef] == "N"
    assert [float(v) for v in gps[ExifTags.GPS.GPSLatitude]] == [52.0, 13.0, 30.0]
    assert gps[ExifTags.GPS.GPSLongitudeRef] == "E"
    assert [float(v) for v in gps[ExifTags.GPS.GPSLongitude]] == [21.0, 0.0, 15.0]
    assert float(gps[ExifTags.GPS.GPSAltitude]) == 120.0
    assert gps[ExifTags.GPS.GPSDateStamp] == "2026:01:02"


def test_icc_profile_round_trip_tiff_and_jpeg(tmp_path: Path, ctx_factory: Any) -> None:
    from nightlab.tools.imageio import read_icc_profile
    from nightlab.tools.local_clahe import ClaheTool

    icc = srgb_profile_bytes()
    img = (np.random.default_rng(0).random((32, 48, 3)) * 65535).astype(np.uint16)
    tif = tmp_path / "A.tif"
    write_tiff16(tif, img, icc)
    assert read_icc_profile(tif) == icc
    assert np.array_equal(read_image(tif), img)
    assert read_icc_profile(tmp_path / "missing.tif") is None

    out_dir = tmp_path / "o"
    out_dir.mkdir()
    clahe_out = ClaheTool().run(tif, out_dir, ctx_factory({"amount": 0.5}))
    assert read_icc_profile(clahe_out) == icc
    jpg = JpegExport().run(clahe_out, out_dir, ctx_factory({}))
    assert read_icc_profile(jpg) == icc

    cam = make_source_jpeg(tmp_path / "C.JPG", orientation=1, icc=icc)
    out2 = tmp_path / "o2"
    out2.mkdir()
    clahe_jpg = ClaheTool().run(cam, out2, ctx_factory({"amount": 0.5}, kind="jpeg"))
    assert read_icc_profile(clahe_jpg) == icc
    assert read_icc_profile(JpegExport().run(clahe_jpg, out2, ctx_factory({}))) == icc

    plain = tmp_path / "plain.tif"
    write_tiff16(plain, img)
    assert read_icc_profile(plain) is None

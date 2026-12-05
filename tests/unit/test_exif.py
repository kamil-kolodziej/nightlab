from fractions import Fraction
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image

from nightlab.tools.exif import Metadata, build_exif, metadata_from_tags, read_metadata
from tests.conftest import make_jpeg_no_exif, make_source_jpeg


class Tag:
    def __init__(self, values: Any) -> None:
        self.values = values


def test_metadata_from_tags_maps_types() -> None:
    tags = {
        "Image Make": Tag("EXAMPLE"),
        "Image Model": Tag("EX-100\x00"),
        "Image DateTime": Tag("2026:12:04 08:58:04"),
        "EXIF DateTimeOriginal": Tag("2026:12:04 08:58:03"),
        "EXIF DateTimeDigitized": Tag("2026:12:04 08:58:02"),
        "EXIF OffsetTimeOriginal": Tag("+02:00"),
        "EXIF ExposureTime": Tag([Fraction(1, 160)]),
        "EXIF FNumber": Tag([Fraction(4, 1)]),
        "EXIF ISOSpeedRatings": Tag([1600]),
        "EXIF FocalLength": Tag([Fraction(30)]),
        "EXIF ExposureBiasValue": Tag([Fraction(-2, 3)]),
        "EXIF LensModel": Tag("30mm F1.4"),
    }
    meta = metadata_from_tags(tags)
    assert meta.make == "EXAMPLE"
    assert meta.model == "EX-100"
    assert meta.datetime_original == "2026:12:04 08:58:03"
    assert meta.offset_time_original == "+02:00"
    assert meta.exposure_time == Fraction(1, 160)
    assert meta.f_number == 4
    assert meta.iso == 1600
    assert meta.exposure_bias == Fraction(-2, 3)
    assert meta.lens_model == "30mm F1.4"


def test_metadata_from_tags_missing_and_fallback_iso() -> None:
    assert metadata_from_tags({}).is_empty
    meta = metadata_from_tags({"EXIF PhotographicSensitivity": Tag([400])})
    assert meta.iso == 400 and not meta.is_empty


def test_build_exif_roundtrip(tmp_path: Path) -> None:
    meta = Metadata(
        make="EXAMPLE",
        model="X",
        datetime_original="2026:12:04 08:58:03",
        offset_time_original="+02:00",
        exposure_time=Fraction(1, 160),
        iso=1600,
        exposure_bias=Fraction(-2, 3),
    )
    path = tmp_path / "x.jpg"
    Image.new("RGB", (8, 8)).save(path, exif=build_exif(meta))
    with Image.open(path) as img:
        exif = img.getexif()
        sub = exif.get_ifd(ExifTags.IFD.Exif)
    assert exif[ExifTags.Base.Make] == "EXAMPLE"
    assert exif[ExifTags.Base.Orientation] == 1
    # DateTime falls back to DateTimeOriginal
    assert exif[ExifTags.Base.DateTime] == "2026:12:04 08:58:03"
    assert sub[ExifTags.Base.OffsetTimeOriginal] == "+02:00"
    assert float(sub[ExifTags.Base.ExposureBiasValue]) == float(Fraction(-2, 3))
    assert sub[ExifTags.Base.ISOSpeedRatings] == 1600


def test_read_metadata_prefers_first_and_fills_gaps(tmp_path: Path) -> None:
    full = make_source_jpeg(tmp_path / "A.JPG")
    bare = make_jpeg_no_exif(tmp_path / "B.jpg")
    meta = read_metadata([bare, full])
    assert meta.make == "TESTCAM"
    assert meta.iso == 1600
    assert meta.f_number == Fraction(14, 5)
    assert read_metadata([bare]).is_empty
    assert read_metadata([tmp_path / "missing.jpg"]).is_empty


def test_capture_timestamp_uses_subseconds_and_offset() -> None:
    from nightlab.tools.exif import capture_timestamp

    base = Metadata(datetime_original="2026:12:04 08:00:00")
    plain = capture_timestamp(base)
    assert plain is not None
    import dataclasses

    assert capture_timestamp(dataclasses.replace(base, subsec_time_original="25")) == plain + 0.25
    assert capture_timestamp(dataclasses.replace(base, subsec_time_original="5")) == plain + 0.5
    plus_one = capture_timestamp(dataclasses.replace(base, offset_time_original="+01:00"))
    assert plus_one == plain - 3600  # 08:00 at +01:00 is 07:00 UTC
    assert capture_timestamp(Metadata()) is None
    assert capture_timestamp(Metadata(datetime_original="not a date")) is None
    junk = dataclasses.replace(base, subsec_time_original="x", offset_time_original="??")
    assert capture_timestamp(junk) == plain  # unusable extras are ignored


def test_read_capture_timestamp_from_files(tmp_path: Path) -> None:
    from nightlab.tools.exif import read_capture_timestamp

    jpeg = make_source_jpeg(tmp_path / "A.JPG")  # DateTimeOriginal 2026:01:02 03:04:05
    stamp = read_capture_timestamp([tmp_path / "missing.ARW", jpeg])
    assert stamp is not None
    assert read_capture_timestamp([make_jpeg_no_exif(tmp_path / "B.JPG")]) is None
    assert read_capture_timestamp([]) is None


def test_capture_timestamp_ignores_non_ascii_digits_in_subseconds() -> None:
    import dataclasses

    from nightlab.tools.exif import capture_timestamp

    base = Metadata(datetime_original="2026:12:04 08:00:00")
    plain = capture_timestamp(base)
    for weird in ("\u00b2", "\u0663", "\u0661\u0662"):  # superscript two, Arabic-Indic digits
        assert capture_timestamp(dataclasses.replace(base, subsec_time_original=weird)) == plain

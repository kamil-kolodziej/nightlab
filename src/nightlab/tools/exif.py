"""Reading source metadata (exifread) and building Pillow EXIF for exported JPEGs."""

import dataclasses
import json
import logging
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import exifread
from PIL import ExifTags, Image
from PIL.TiffImagePlugin import IFDRational

from nightlab.kinds import KIND_PRIORITY, kind_of
from nightlab.tools.base import PhotoError
from nightlab.tools.external import run_program, version_problem

log = logging.getLogger(__name__)

_IFD_EXIF = ExifTags.IFD.Exif


@dataclass(frozen=True)
class Metadata:
    """The subset of camera metadata nightlab carries into exported JPEGs."""

    make: str | None = None
    model: str | None = None
    datetime: str | None = None
    datetime_original: str | None = None
    datetime_digitized: str | None = None
    offset_time_original: str | None = None
    subsec_time_original: str | None = None
    exposure_time: Fraction | None = None
    f_number: Fraction | None = None
    iso: int | None = None
    focal_length: Fraction | None = None
    exposure_bias: Fraction | None = None
    lens_model: str | None = None
    offset_time_digitized: str | None = None
    flash: int | None = None
    white_balance: int | None = None
    exposure_program: int | None = None
    metering_mode: int | None = None
    artist: str | None = None
    copyright: str | None = None
    #: GPS IFD as (tag id, value) pairs; values are str, int, Fraction or tuples of Fraction
    gps: tuple[tuple[int, Any], ...] = ()

    @property
    def is_empty(self) -> bool:
        return all(getattr(self, f.name) in (None, ()) for f in dataclasses.fields(self))


def _values(tags: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        tag = tags.get(key)
        if tag is not None and getattr(tag, "values", None) not in (None, "", []):
            return tag.values
    return None


def _text(tags: Mapping[str, Any], *keys: str) -> str | None:
    value = _values(tags, *keys)
    if isinstance(value, list):
        value = value[0] if value else None
    if value is None:
        return None
    text = str(value).replace("\x00", "").strip()
    return text or None


def _fraction(tags: Mapping[str, Any], *keys: str) -> Fraction | None:
    value = _values(tags, *keys)
    if isinstance(value, list):
        value = value[0] if value else None
    if value is None:
        return None
    try:
        return Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _integer(tags: Mapping[str, Any], *keys: str) -> int | None:
    value = _values(tags, *keys)
    if isinstance(value, list):
        value = value[0] if value else None
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


#: exifread key, GPS IFD tag id, value kind
_GPS_TAGS: tuple[tuple[str, int, str], ...] = (
    ("GPS GPSLatitudeRef", 1, "str"),
    ("GPS GPSLatitude", 2, "rationals"),
    ("GPS GPSLongitudeRef", 3, "str"),
    ("GPS GPSLongitude", 4, "rationals"),
    ("GPS GPSAltitudeRef", 5, "int"),
    ("GPS GPSAltitude", 6, "rational"),
    ("GPS GPSTimeStamp", 7, "rationals"),
    ("GPS GPSDate", 29, "str"),
)


def _gps(tags: Mapping[str, Any]) -> tuple[tuple[int, Any], ...]:
    found: list[tuple[int, Any]] = []
    for key, tag_id, kind in _GPS_TAGS:
        value: Any
        if kind == "str":
            value = _text(tags, key)
        elif kind == "int":
            value = _integer(tags, key)
        elif kind == "rational":
            value = _fraction(tags, key)
        else:
            raw = _values(tags, key)
            try:
                value = tuple(Fraction(v) for v in raw) if isinstance(raw, list) and raw else None
            except (TypeError, ValueError, ZeroDivisionError):
                value = None
        if value is not None:
            found.append((tag_id, value))
    return tuple(found)


def metadata_from_tags(tags: Mapping[str, Any]) -> Metadata:
    """Map an exifread tag dict (key -> object with `.values`) to `Metadata`."""
    return Metadata(
        make=_text(tags, "Image Make"),
        model=_text(tags, "Image Model"),
        datetime=_text(tags, "Image DateTime"),
        datetime_original=_text(tags, "EXIF DateTimeOriginal"),
        datetime_digitized=_text(tags, "EXIF DateTimeDigitized"),
        offset_time_original=_text(tags, "EXIF OffsetTimeOriginal"),
        subsec_time_original=_text(tags, "EXIF SubSecTimeOriginal"),
        exposure_time=_fraction(tags, "EXIF ExposureTime"),
        f_number=_fraction(tags, "EXIF FNumber"),
        iso=_integer(tags, "EXIF ISOSpeedRatings", "EXIF PhotographicSensitivity"),
        focal_length=_fraction(tags, "EXIF FocalLength"),
        exposure_bias=_fraction(tags, "EXIF ExposureBiasValue"),
        lens_model=_text(tags, "EXIF LensModel"),
        offset_time_digitized=_text(tags, "EXIF OffsetTimeDigitized"),
        flash=_integer(tags, "EXIF Flash"),
        white_balance=_integer(tags, "EXIF WhiteBalance"),
        exposure_program=_integer(tags, "EXIF ExposureProgram"),
        metering_mode=_integer(tags, "EXIF MeteringMode"),
        artist=_text(tags, "Image Artist"),
        copyright=_text(tags, "Image Copyright"),
        gps=_gps(tags),
    )


def read_file_metadata(path: Path) -> Metadata:
    """Read metadata from one file; unreadable files yield empty metadata."""
    try:
        with path.open("rb") as handle:
            tags = exifread.process_file(handle, details=False)
    except Exception as exc:
        log.warning("cannot read EXIF from %s: %s", path.name, exc)
        return Metadata()
    return metadata_from_tags(tags)


def read_metadata(paths: Iterable[Path]) -> Metadata:
    """Merge metadata of the source files, preferring RAW over the camera JPEG."""
    ordered = sorted(
        paths, key=lambda p: KIND_PRIORITY.index(k) if (k := kind_of(p)) in KIND_PRIORITY else 99
    )
    merged = Metadata()
    for path in ordered:
        found = read_file_metadata(path)
        updates = {
            f.name: getattr(found, f.name)
            for f in dataclasses.fields(found)
            if getattr(merged, f.name) in (None, ()) and getattr(found, f.name) not in (None, ())
        }
        merged = dataclasses.replace(merged, **updates)
    return merged


def capture_timestamp(meta: Metadata) -> float | None:
    """Seconds since the epoch of `DateTimeOriginal` (+ sub-seconds, + offset if present).

    Without an offset the time is taken as UTC; only differences between photos matter. An
    invalid offset is treated as no offset, an invalid sub-second part as absent.
    Returns None if there is no usable `DateTimeOriginal`.
    """
    if not meta.datetime_original:
        return None
    try:
        moment = datetime.strptime(meta.datetime_original.strip(), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    zone = UTC
    if meta.offset_time_original:
        try:
            parsed = datetime.strptime(meta.offset_time_original.strip(), "%z")
            zone = timezone(parsed.utcoffset() or timedelta(0))
        except ValueError:
            pass
    seconds = moment.replace(tzinfo=zone).timestamp()
    digits = (meta.subsec_time_original or "").strip()
    if digits.isascii() and digits.isdigit():
        seconds += float("0." + digits)
    return seconds


def read_capture_timestamp(paths: Iterable[Path]) -> float | None:
    """`capture_timestamp` of the merged metadata of the files (RAW preferred)."""
    return capture_timestamp(read_metadata(paths))


def _rational(value: Fraction) -> IFDRational:
    return IFDRational(value.numerator, value.denominator)


def build_exif(meta: Metadata) -> Image.Exif:
    """Build a Pillow `Exif` with the metadata; Orientation is always 1 (pixels are upright)."""
    exif = Image.Exif()
    base = ExifTags.Base
    if meta.make:
        exif[base.Make] = meta.make
    if meta.model:
        exif[base.Model] = meta.model
    when = meta.datetime or meta.datetime_original
    if when:
        exif[base.DateTime] = when
    exif[base.Orientation] = 1

    sub = exif.get_ifd(_IFD_EXIF)
    if meta.datetime_original:
        sub[base.DateTimeOriginal] = meta.datetime_original
    if meta.datetime_digitized:
        sub[base.DateTimeDigitized] = meta.datetime_digitized
    if meta.offset_time_original:
        sub[base.OffsetTimeOriginal] = meta.offset_time_original
    if meta.exposure_time is not None:
        sub[base.ExposureTime] = _rational(meta.exposure_time)
    if meta.f_number is not None:
        sub[base.FNumber] = _rational(meta.f_number)
    if meta.iso is not None:
        sub[base.ISOSpeedRatings] = meta.iso
    if meta.focal_length is not None:
        sub[base.FocalLength] = _rational(meta.focal_length)
    if meta.exposure_bias is not None:
        sub[base.ExposureBiasValue] = _rational(meta.exposure_bias)
    if meta.lens_model:
        sub[base.LensModel] = meta.lens_model
    if meta.offset_time_digitized:
        sub[base.OffsetTimeDigitized] = meta.offset_time_digitized
    for tag, value in (
        (base.Flash, meta.flash),
        (base.WhiteBalance, meta.white_balance),
        (base.ExposureProgram, meta.exposure_program),
        (base.MeteringMode, meta.metering_mode),
    ):
        if value is not None:
            sub[tag] = value
    if meta.artist:
        exif[base.Artist] = meta.artist
    if meta.copyright:
        exif[base.Copyright] = meta.copyright
    if meta.gps:
        gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
        for tag_id, value in meta.gps:
            gps_ifd[tag_id] = _to_pillow(value)
    return exif


def _to_pillow(value: Any) -> Any:
    if isinstance(value, Fraction):
        return _rational(value)
    if isinstance(value, tuple):
        return tuple(_to_pillow(v) for v in value)
    return value


# ----------------------------------------------------------------- burst information
EXIFTOOL = "exiftool"
EXIFTOOL_TIMEOUT = 60.0
EXIFTOOL_BATCH = 200
_BURST_TAGS = (
    "BurstUUID",
    "SequenceImageNumber",
    "ReleaseMode",
    "ReleaseMode2",
    "ContinuousDrive",
    "DriveMode",
)
_CONTINUOUS_TAGS = ("ReleaseMode", "ReleaseMode2", "ContinuousDrive", "DriveMode")


@dataclass(frozen=True)
class BurstInfo:
    """What the camera recorded about continuous shooting, as far as exiftool knows it."""

    #: identifier shared by all shots of a burst (some cameras and phones write one)
    uuid: str | None = None
    #: the drive mode was a continuous or burst mode
    continuous: bool = False
    #: position of the shot within its sequence, if the camera numbers them
    sequence_index: int | None = None


def read_burst_info(paths: Sequence[Path]) -> dict[Path, BurstInfo]:
    """Burst information of files, read with one exiftool call per 200 files.

    Returns an empty dict if exiftool is not installed or fails; a photo without usable data
    maps to an empty `BurstInfo`.
    """
    if not paths or shutil.which(EXIFTOOL) is None or version_problem(EXIFTOOL):
        return {}
    found: dict[Path, BurstInfo] = {}
    for start in range(0, len(paths), EXIFTOOL_BATCH):
        chunk = list(paths[start : start + EXIFTOOL_BATCH])
        command = [EXIFTOOL, "-json", "-q", *(f"-{tag}" for tag in _BURST_TAGS), "--"]
        try:
            result = run_program([*command, *map(str, chunk)], EXIFTOOL_TIMEOUT)
            entries = json.loads(result.stdout) if result.returncode == 0 else None
        except (PhotoError, ValueError) as exc:
            log.debug("exiftool burst information unavailable: %s", exc)
            return {}
        if not isinstance(entries, list):
            return {}
        by_name = {str(p): p for p in chunk}
        for entry in entries:
            if isinstance(entry, dict) and str(entry.get("SourceFile")) in by_name:
                found[by_name[str(entry["SourceFile"])]] = _burst_from_entry(entry)
    return found


def _burst_from_entry(entry: Mapping[str, Any]) -> BurstInfo:
    uuid = entry.get("BurstUUID")
    modes = " ".join(str(entry.get(tag, "")) for tag in _CONTINUOUS_TAGS).lower()
    index = entry.get("SequenceImageNumber")
    return BurstInfo(
        uuid=str(uuid) if uuid else None,
        continuous="continuous" in modes or "burst" in modes,
        sequence_index=index if isinstance(index, int) and not isinstance(index, bool) else None,
    )


def burst_info(files: Iterable[Path], infos: Mapping[Path, BurstInfo]) -> BurstInfo | None:
    """The burst information of a photo's files (RAW preferred), or None if none is known."""
    ordered = sorted(
        files, key=lambda p: KIND_PRIORITY.index(k) if (k := kind_of(p)) in KIND_PRIORITY else 99
    )
    for path in ordered:
        if path in infos:
            return infos[path]
    return None

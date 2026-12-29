"""Builds the test set of the acceptance harness from a manifest of openly licensed photos.

    uv run python -m tests.acceptance.build_testset ROOT [--manifest FILE]

downloads the photos into `ROOT/sources/`, puts them into `ROOT/input/`, links them into
`ROOT/sets/<stage>/` and copies the manifest, so that `NIGHTLAB_TESTSET=ROOT` works with the
harness. The fields of a manifest entry are described at the top of `testset-manifest.toml`.
Run one builder per set at a time: it clears the unfinished downloads it finds.
"""

import argparse
import dataclasses
import http.client
import itertools
import math
import os
import re
import shutil
import sys
import time
import tomllib
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import cv2
import numpy as np
from PIL import ExifTags, Image

from nightlab import models
from nightlab.fileops import umask_mode
from nightlab.kinds import kind_of
from nightlab.report import escape_control
from nightlab.tools.exif import build_exif, read_capture_timestamp, read_file_metadata

MANIFEST = "testset-manifest.toml"
USER_AGENT = "nightlab-testset-builder/1.0 (downloads openly licensed test photos one at a time)"
#: Ids, file names and stage names: single path parts that are not hidden.
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
MAX_SIZE = 200_000_000  # bytes of one download
PAUSE = 20  # seconds between two downloads
MIN_WAIT = 30  # seconds before a busy server is asked again, at least
MAX_WAIT = 900  # seconds; a server that asks for more is left alone
MAX_REFUSALS = 3  # of one file in a row; then the host is left alone
#: Operations of derived photos and the values each one takes.
OPS: dict[str, tuple[str, ...]] = {
    "ev": ("ev",),
    "gauss": ("sigma",),
    "motion": ("length", "angle"),
    "crop": ("box",),
    "resize": ("scale",),
    "rotate": ("deg",),
    "jpeg_quality": ("quality",),
}
GPS_TIME_TAGS = (7, 29)  # GPSTimeStamp, GPSDateStamp
SERIES_GAP = 10  # seconds; closer capture times are warned about
TIME = re.compile(r"\d{4}:\d\d:\d\d \d\d:\d\d:\d\d(\.\d+)?", re.ASCII)

Entry = dict[str, Any]


def load(path: Path) -> list[Entry]:
    """The `[[photo]]` entries of a manifest, validated in full (ValueError if malformed)."""
    photos = tomllib.loads(path.read_text(encoding="utf-8")).get("photo")
    if not isinstance(photos, list) or not photos or not all(isinstance(p, dict) for p in photos):
        raise ValueError("no [[photo]] entries")
    seen: set[str] = set()
    for number, entry in enumerate(photos, 1):
        name = entry.get("id", f"photo {number}")
        try:
            check_entry(entry)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from None
        if entry["id"].lower() in seen:  # the file stem is the id, so this covers files too
            raise ValueError(f"{name}: duplicate id")
        seen.add(entry["id"].lower())
    downloads = {entry["id"] for entry in photos if "url" in entry}
    for entry in photos:
        if "from" in entry and entry["from"] not in downloads:
            raise ValueError(f"{entry['id']}: from {entry['from']!r} is not a downloaded photo")
    return photos


def check_entry(entry: Entry) -> None:
    _require_text(entry, "id", "file")
    for field in ("purpose", "expect"):  # empty for a photo that is only a source
        if not isinstance(entry.get(field), str):
            raise ValueError(f"{field} is missing or not a text")
    _require_text(entry, *(field for field in ("title", "camera") if field in entry))
    for field in ("id", "file"):
        if not SAFE_NAME.fullmatch(entry[field]):
            raise ValueError(f"{field} {entry[field]!r} is not a safe name")
    if Path(entry["file"]).stem != entry["id"]:
        raise ValueError(f"the stem of file {entry['file']!r} is not the id")
    stages = entry.get("stages")
    if not isinstance(stages, list) or not all(
        isinstance(stage, str) and SAFE_NAME.fullmatch(stage) for stage in stages
    ):
        raise ValueError("stages must be a list of safe stage names")
    if not isinstance(entry.get("input", True), bool):
        raise ValueError("input must be true or false")
    if ("url" in entry) == ("from" in entry):
        raise ValueError("needs exactly one of url and from")
    if "url" in entry:
        _check_download(entry)
    else:
        _check_derived(entry)
    if "time" in entry:
        _require_jpeg(entry)
        _check_time(entry["time"])


def _require_text(entry: Entry, *fields: str) -> None:
    for field in fields:
        if not isinstance(entry.get(field), str) or not entry[field]:
            raise ValueError(f"{field} is missing or not a text")


def _require_jpeg(entry: Entry) -> None:
    if kind_of(Path(entry["file"])) != "jpeg":
        raise ValueError("a derived photo and a photo with time must be a JPEG file")


def _check_download(entry: Entry) -> None:
    _require_text(entry, "url", "sha256", "page", "license", "license_url", "author")
    if "size" not in entry:
        raise ValueError("size is missing")
    spec_of(entry)  # https, 64 hex digits, a positive size
    if entry["size"] > MAX_SIZE:
        raise ValueError(f"size is over {MAX_SIZE} bytes")
    for field in ("page", "license_url"):  # they go into the links of ATTRIBUTION.md
        _check_link(entry, field)


def _check_link(entry: Entry, field: str) -> None:
    value = entry[field]
    bad = any(
        char in "<>|"
        or (char != " " and (char.isspace() or unicodedata.category(char).startswith("C")))
        for char in value
    )
    if bad or urlsplit(value).scheme != "https":
        raise ValueError(f"{field} must be an https address on one line, without <, > or |")


def _check_derived(entry: Entry) -> None:
    _require_text(entry, "from")
    _require_jpeg(entry)
    ops = entry.get("ops")
    if not isinstance(ops, list):
        raise ValueError("ops must be a list of operations")
    for op in ops:
        if not isinstance(op, dict) or not isinstance(op.get("op"), str) or op["op"] not in OPS:
            raise ValueError(f"unknown op in {op!r}")
        name, values = op["op"], {key: value for key, value in op.items() if key != "op"}
        if set(values) != set(OPS[name]):
            raise ValueError(f"op {name} takes: {', '.join(OPS[name])}")
        if name == "crop":
            box = values["box"]
            numbers = box if isinstance(box, list) and len(box) == 4 else [None]
        else:
            numbers = list(values.values())
        if not all(
            isinstance(n, int | float) and not isinstance(n, bool) and abs(n) < math.inf
            for n in numbers
        ):
            raise ValueError(f"op {name}: every value must be a finite number (crop: four)")
        _check_range(name, values)


def _check_range(name: str, values: Entry) -> None:
    if name == "motion":
        length = values["length"]
        if not (isinstance(length, int) and 1 <= length <= 1000):
            raise ValueError("op motion: length must be a whole number of pixels from 1 to 1000")
    elif name == "resize" and not 0 < values["scale"] <= 4:
        raise ValueError("op resize: scale must be over 0 and at most 4")
    elif name == "jpeg_quality" and not 1 <= values["quality"] <= 100:
        raise ValueError("op jpeg_quality: quality must be from 1 to 100")
    elif name == "crop":
        x0, y0, x1, y1 = values["box"]
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("op crop: box is [x0, y0, x1, y1] within 0..1 with x0 < x1, y0 < y1")


def _check_time(stamp: object) -> None:
    if not isinstance(stamp, str) or not TIME.fullmatch(stamp):
        raise ValueError('time must be "YYYY:MM:DD HH:MM:SS[.ff]"')
    try:
        datetime.strptime(stamp[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        raise ValueError(f"time {stamp!r} is not a real date") from None


def http_fetch(url: str, timeout: float) -> models.Response:
    """Like nightlab's own download fetch (https only), with a User-Agent that says who asks."""
    opener = urllib.request.build_opener(models.HttpsOnlyRedirectHandler)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return models._UrllibResponse(opener.open(request, timeout=timeout))


def spec_of(entry: Entry) -> models.ModelSpec:
    """The download of an entry, for nightlab's downloader (ValueError if malformed)."""
    return models.ModelSpec(
        name=entry["id"],
        url=entry["url"],
        sha256=entry["sha256"],
        size=entry["size"],
        license=entry["license"],
        license_url=entry["license_url"],
        source=entry["page"],
    )


def retry_wait(retry_after: str | None, refusals: int) -> int:
    """Seconds to wait after the given refusal (1, 2, ...), as long as the server asks."""
    value = (retry_after or "").strip()
    if value.isascii() and value.isdigit():
        return max(MIN_WAIT, int(value))
    return MIN_WAIT * refusals


def download(
    spec: models.ModelSpec, dest: Path, fetch: models.Fetch, sleep: Callable[[float], None]
) -> bool:
    """One file with nightlab's model downloader, asked again while the server is busy.

    False: the server is too busy and its host should get no more requests in this run.
    """
    deadline = models.download_deadline(spec.size)
    refusals = 0
    while True:
        try:
            models._download(spec, dest, fetch, models.DEFAULT_TIMEOUT, deadline)
            return True
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 503):
                raise
            refusals += 1
            wait = retry_wait(exc.headers.get("Retry-After"), refusals)
            if refusals == MAX_REFUSALS or wait > MAX_WAIT:
                return False
            print(f"server busy, waiting {wait} s", flush=True)
            sleep(wait)


def download_all(
    photos: list[Entry], sources: Path, fetch: models.Fetch, sleep: Callable[[float], None]
) -> dict[str, str]:
    """Download the missing sources one at a time; returns why each failed id failed."""
    failed: dict[str, str] = {}
    busy: set[str] = set()  # hosts that get no more requests
    requested = False
    for entry in photos:
        if "url" not in entry:
            continue
        spec, dest = spec_of(entry), sources / entry["file"]
        if dest.is_file() and models.file_sha256(dest) == spec.sha256:
            continue
        host = urlsplit(spec.url).hostname or ""
        if host not in busy:
            if requested:
                sleep(PAUSE)
            requested = True
            print(f"download {entry['id']}: {escape_control(spec.url)}", flush=True)
            try:
                if not download(spec, dest, fetch, sleep):
                    busy.add(host)
            except (models.ModelError, OSError, ValueError, http.client.HTTPException) as exc:
                failed[entry["id"]] = str(exc)
        if host in busy:
            failed[entry["id"]] = f"{host} is busy, run again later"
    return failed


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def _ev(img: np.ndarray, ev: float) -> np.ndarray:
    lin = _srgb_to_linear(img.astype(np.float32) / 255.0) * (2.0**ev)
    return np.round(_linear_to_srgb(lin) * 255.0).astype(np.uint8)


def _gauss(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


def _motion(img: np.ndarray, length: int, angle: float) -> np.ndarray:
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    centre = (length / 2 - 0.5, length / 2 - 0.5)
    kernel = cv2.warpAffine(kernel, cv2.getRotationMatrix2D(centre, angle, 1.0), (length, length))
    return cv2.filter2D(img, -1, kernel / kernel.sum())


def _crop(img: np.ndarray, box: list[float]) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    return img[round(y0 * h) : round(y1 * h), round(x0 * w) : round(x1 * w)].copy()


def _resize(img: np.ndarray, scale: float) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def _rotate(img: np.ndarray, deg: float) -> np.ndarray:
    """Rotate counter-clockwise by `deg`, then crop to the inner rectangle of the same shape."""
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    out = cv2.warpAffine(img, matrix, (w, h), flags=cv2.INTER_LANCZOS4)
    a = math.radians(abs(deg))
    scale = 1.0 / (math.cos(a) + math.sin(a) * max(w / h, h / w))
    cw, ch = int(w * scale), int(h * scale)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return out[y0 : y0 + ch, x0 : x0 + cw].copy()


PIXEL_OPS: dict[str, Callable[..., np.ndarray]] = {
    "ev": _ev,
    "gauss": _gauss,
    "motion": _motion,
    "crop": _crop,
    "resize": _resize,
    "rotate": _rotate,
}


def camera_exif(source: Path, stamp: str | None, orientation: int) -> Image.Exif:
    """The camera EXIF of `source`, with the capture time `stamp` or none at all."""
    meta = read_file_metadata(source)
    main, _, digits = (stamp or "").partition(".")
    meta = dataclasses.replace(
        meta,
        datetime=None,
        datetime_original=main or None,
        datetime_digitized=main or None,
        offset_time_original=None,
        offset_time_digitized=None,
        gps=tuple(item for item in meta.gps if item[0] not in GPS_TIME_TAGS),
    )
    exif = build_exif(meta)
    exif[ExifTags.Base.Orientation] = orientation
    if digits:
        sub = exif.get_ifd(ExifTags.IFD.Exif)
        sub[ExifTags.Base.SubsecTimeOriginal] = digits
        sub[ExifTags.Base.SubsecTimeDigitized] = digits
    return exif


def with_exif(jpeg: bytes, exif: Image.Exif) -> bytes:
    """`jpeg` with its Exif APP1 segment replaced; the image data stays byte for byte."""
    if not jpeg.startswith(b"\xff\xd8"):
        raise ValueError("not a JPEG file")
    payload = exif.tobytes()
    segment = b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload
    kept: list[bytes] = []
    pos = 2
    while jpeg[pos : pos + 1] == b"\xff" and jpeg[pos + 1 : pos + 2] != b"\xda":  # to the scan
        end = pos + 2 + int.from_bytes(jpeg[pos + 2 : pos + 4], "big")
        part = jpeg[pos:end]
        if not (part.startswith(b"\xff\xe1") and part[4:10] == b"Exif\0\0"):
            kept.append(part)
        pos = end
    after_jfif = 1 if kept and kept[0].startswith(b"\xff\xe0") else 0
    kept.insert(after_jfif, segment)
    return jpeg[:2] + b"".join(kept) + jpeg[pos:]


def stamped(source: Path, stamp: str) -> bytes:
    """The photo with the capture time `stamp`: only its EXIF segment is rewritten."""
    with Image.open(source) as image:
        orientation = image.getexif().get(ExifTags.Base.Orientation, 1)
    return with_exif(source.read_bytes(), camera_exif(source, stamp, orientation))


def derive(entry: Entry, source: Path) -> bytes:
    """The JPEG of a derived photo: the source upright, the operations applied in order."""
    img: np.ndarray | None = cv2.imread(str(source), cv2.IMREAD_COLOR)  # applies the orientation
    if img is None:
        raise ValueError(f"cannot read {source.name}")
    quality = 95
    for op in entry["ops"]:
        values = {key: value for key, value in op.items() if key != "op"}
        if op["op"] == "jpeg_quality":
            quality = int(values["quality"])
        else:
            img = PIXEL_OPS[op["op"]](img, **values)
    ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("cannot encode the JPEG")
    return with_exif(encoded.tobytes(), camera_exif(source, entry.get("time"), 1))


def link_or_copy(source: Path, dest: Path) -> None:
    """Make `dest` a hard link of `source` (a copy where linking fails), atomically."""
    if dest.exists() and not dest.is_symlink() and dest.samefile(source):
        return  # renaming a link over another link of the same file would leave both
    tmp = dest.with_name(f".tmp-{dest.name}")
    tmp.unlink(missing_ok=True)
    try:
        try:
            os.link(os.path.realpath(source), tmp)  # a link of the file, not of a symlink
        except OSError:
            shutil.copyfile(source, tmp)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def write_atomic(dest: Path, data: bytes) -> None:
    tmp = dest.with_name(f".tmp-{dest.name}")
    tmp.unlink(missing_ok=True)
    try:
        tmp.write_bytes(data)
        tmp.chmod(umask_mode())
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def build_input(
    photos: list[Entry], sources: Path, inp: Path, failed: dict[str, str]
) -> list[Entry]:
    """Put the photos into `inp`; returns those that made it, adds the others to `failed`."""
    by_id = {entry["id"]: entry for entry in photos}
    not_downloaded = set(failed)
    built = []
    for entry in photos:
        if not entry.get("input", True):
            continue
        pid, dest = entry["id"], inp / entry["file"]
        source = by_id[entry.get("from", pid)]
        if pid not in failed and source["id"] in not_downloaded:
            failed[pid] = f"its source {source['id']} was not downloaded"
        if pid not in failed:
            try:
                if "from" in entry:
                    write_atomic(dest, derive(entry, sources / source["file"]))
                elif "time" in entry:
                    write_atomic(dest, stamped(sources / entry["file"], entry["time"]))
                else:
                    link_or_copy(sources / entry["file"], dest)
                built.append(entry)
                continue
            except Exception as exc:  # whatever is wrong with it, the others go on
                failed[pid] = " ".join(str(exc).split())
        if dest.is_symlink() or not dest.is_dir():  # a folder there is not ours
            dest.unlink(missing_ok=True)  # never leave an older version of the photo in the set
    return built


def link_sets(built: list[Entry], sets: Path) -> list[Path]:
    """Make the `sets/<stage>/` links of the photos and remove other symlinks in `sets/`.

    Returns the files that are in the way of a link or of its folder.
    """
    wanted = {sets / stage / entry["file"] for entry in built for stage in entry["stages"]}
    for folder in sets.iterdir():
        if folder.is_symlink():
            folder.unlink()
        elif folder.is_dir():
            for link in folder.iterdir():
                if link.is_symlink() and link not in wanted:
                    link.unlink()
    in_the_way: set[Path] = set()
    for link in sorted(wanted):
        if link.parent.exists() and not link.parent.is_dir():
            in_the_way.add(link.parent)
            continue
        link.parent.mkdir(exist_ok=True)
        if link.exists() and not link.is_symlink():
            in_the_way.add(link)
            continue
        tmp = link.with_name(f".tmp-{link.name}")
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(Path("../../input") / link.name)
        os.replace(tmp, link)
    return sorted(in_the_way)


def capture_time_warnings(built: list[Entry], inp: Path) -> list[str]:
    """Photos taken close together would be judged as one series: name the unintended ones."""
    timed = []
    for entry in built:
        seconds = read_capture_timestamp([inp / entry["file"]])
        if seconds is not None:
            timed.append((seconds, entry["id"], "time" in entry))
    return [
        f"capture times of {a} and {b} are {later - earlier:.1f} s apart"
        for (earlier, a, meant_a), (later, b, meant_b) in itertools.combinations(sorted(timed), 2)
        if later - earlier < SERIES_GAP and not (meant_a and meant_b)
    ]


def _cell(text: str) -> str:
    """A text for a cell or a link label of a Markdown table."""
    return re.sub(r"([\\\[\]|<])", r"\\\1", " ".join(text.split()))


def attribution(photos: list[Entry]) -> str:
    """The sources, authors and licences of the photos, as `ATTRIBUTION.md`."""
    by_id = {entry["id"]: entry for entry in photos}
    lines = [
        "# Sources and licences of the test set",
        "",
        "Derived photos are modified (crop, blur, exposure, rotation, resize) from their source.",
        "",
        "| id | photo | author | licence |",
        "|---|---|---|---|",
    ]
    for entry in photos:
        source = by_id[entry.get("from", entry["id"])]
        photo = f"[{_cell(source.get('title', source['file']))}](<{source['page']}>)"
        if "from" in entry:
            photo = f"derived from {source['id']} (modified): {photo}"
        licence = f"[{_cell(source['license'])}](<{source['license_url']}>)"
        lines.append(f"| {entry['id']} | {photo} | {_cell(source['author'])} | {licence} |")
    return "\n".join(lines) + "\n"


def is_test_set(root: Path) -> bool:
    """May the builder write here: a new folder, an empty one or an earlier test set."""
    if not root.exists():
        return True
    return root.is_dir() and ((root / "sources").is_dir() or not any(root.iterdir()))


def main(
    argv: Sequence[str] | None = None,
    *,
    fetch: models.Fetch = http_fetch,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    parser = argparse.ArgumentParser(description="Build the acceptance test set.")
    parser.add_argument("root", type=Path, help="folder of the test set")
    parser.add_argument(
        "--manifest", type=Path, default=Path(__file__).with_name(MANIFEST), metavar="FILE"
    )
    args = parser.parse_args(argv)
    root: Path = args.root
    try:
        photos = load(args.manifest)
        manifest = args.manifest.read_bytes()
    except (OSError, ValueError) as exc:
        print(f"error: {args.manifest}: {escape_control(str(exc))}", file=sys.stderr)
        return 2
    if not is_test_set(root):
        print(f"error: {root} is not a test set (not empty, no sources/ folder)", file=sys.stderr)
        return 2

    sources, inp, sets = root / "sources", root / "input", root / "sets"
    for folder in (inp, sets):  # written and cleaned: nothing may lead out of the set
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            print(f"error: {folder} is not a folder (or is a symlink)", file=sys.stderr)
            return 2
    for folder in (sources, inp, sets):
        folder.mkdir(parents=True, exist_ok=True)
    models._sweep_stale_downloads(sources)  # temporary files of an interrupted run
    failed = download_all(photos, sources, fetch, sleep)
    built = build_input(photos, sources, inp, failed)
    in_the_way = link_sets(built, sets)
    known = {entry["file"] for entry in photos if entry.get("input", True)}
    unknown = sorted(path for path in inp.iterdir() if path.name not in known)
    write_atomic(root / "ATTRIBUTION.md", attribution(photos).encode("utf-8"))
    write_atomic(root / MANIFEST, manifest)
    for message in capture_time_warnings(built, inp):
        print(f"warning: {message}")
    raw = sum(1 for entry in built if kind_of(Path(entry["file"])) == "raw")
    print(f"done: {len(built)} photos ({raw} RAW) in {root}")
    for path in unknown:
        name = escape_control(path.name)
        print(f"not in the manifest, not touched: input/{name}", file=sys.stderr)
    for path in in_the_way:
        name = escape_control(str(path.relative_to(root)))
        print(f"in the way, not touched: {name}", file=sys.stderr)
    for pid, reason in failed.items():
        print(f"left out {pid}: {escape_control(reason)}", file=sys.stderr)
    return 1 if failed or unknown or in_the_way else 0


if __name__ == "__main__":
    sys.exit(main())

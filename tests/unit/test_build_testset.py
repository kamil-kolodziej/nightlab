"""The builder of the acceptance test set (no network: a fake server answers the downloads)."""

import hashlib
import io
import json
import os
import re
import urllib.error
from collections.abc import Mapping
from datetime import UTC, datetime
from email.message import Message
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import ExifTags, Image
from PIL.TiffImagePlugin import IFDRational

from nightlab import config, registry
from nightlab.tools.exif import read_capture_timestamp
from tests.acceptance import build_testset, harness


class Response(io.BytesIO):
    def __init__(self, data: bytes, url: str) -> None:
        super().__init__(data)
        self.url = url

    def geturl(self) -> str:
        return self.url


class Server:
    """A fake `fetch` and `sleep`: serves `files`, raises the queued `errors` first."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.errors: dict[str, list[Exception]] = {}
        self.log: list[str | float] = []  # fetched URLs and seconds slept, in order

    def fetch(self, url: str, timeout: float) -> Response:
        self.log.append(url)
        if self.errors.get(url):
            raise self.errors[url].pop(0)
        return Response(self.files[url], url)

    def sleep(self, seconds: float) -> None:
        self.log.append(seconds)

    @property
    def requests(self) -> list[str]:
        return [item for item in self.log if isinstance(item, str)]

    @property
    def sleeps(self) -> list[float]:
        return [item for item in self.log if not isinstance(item, str)]


def jpeg(seed: int = 0, exif: Image.Exif | None = None, size: tuple[int, int] = (64, 48)) -> bytes:
    """A small noise JPEG."""
    pixels = np.random.default_rng(seed).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    out = io.BytesIO()
    Image.fromarray(pixels).save(
        out, "JPEG", quality=90, exif=Image.Exif() if exif is None else exif
    )
    return out.getvalue()


def downloaded(
    server: Server,
    pid: str,
    data: bytes | None = None,
    host: str = "photos.example.org",
    **extra: Any,
) -> dict[str, Any]:
    """A manifest entry of a photo that the server serves."""
    data = jpeg(len(server.files)) if data is None else data
    url = f"https://{host}/{pid}.jpg"
    server.files[url] = data
    entry = {
        "id": pid,
        "file": f"{pid}.jpg",
        "stages": ["cull.blur"],
        "purpose": "a test photo",
        "expect": "kept",
        "url": url,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
        "page": f"https://photos.example.org/page/{pid}",
        "license": "CC0 1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "author": "A. Photographer",
    }
    return entry | extra


def derived(pid: str, source: str, ops: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    entry = {
        "id": pid,
        "file": f"{pid}.jpg",
        "stages": ["cull.blur"],
        "purpose": "a derived photo",
        "expect": "rejected",
        "from": source,
        "ops": ops,
    }
    return entry | extra


def toml_value(value: Any) -> str:
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{k} = {toml_value(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    if isinstance(value, float):
        return repr(value)  # TOML writes inf and nan like Python
    return json.dumps(value)


def write_manifest(path: Path, *photos: dict[str, Any]) -> Path:
    blocks = [
        "[[photo]]\n" + "".join(f"{k} = {toml_value(v)}\n" for k, v in photo.items())
        for photo in photos
    ]
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path


def build(tmp_path: Path, server: Server, *photos: dict[str, Any]) -> int:
    """Run the builder on `tmp_path / "set"` with a manifest of `photos`."""
    manifest = write_manifest(tmp_path / "manifest.toml", *photos)
    return build_testset.main(
        [str(tmp_path / "set"), "--manifest", str(manifest)],
        fetch=server.fetch,
        sleep=server.sleep,
    )


@pytest.fixture
def server() -> Server:
    return Server()


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "set"


def test_builds_the_folders_of_a_downloaded_photo(
    tmp_path: Path, root: Path, server: Server, capsys: pytest.CaptureFixture[str]
) -> None:
    data = jpeg()
    entry = downloaded(server, "a-01", data, stages=["cull.blur", "local.clahe"])
    source_only = downloaded(server, "a-02", input=False)

    assert build(tmp_path, server, entry, source_only) == 0

    assert (root / "sources" / "a-01.jpg").read_bytes() == data
    assert sorted(p.name for p in (root / "input").iterdir()) == ["a-01.jpg"]
    assert os.path.samefile(root / "input" / "a-01.jpg", root / "sources" / "a-01.jpg")
    for stage in ("cull.blur", "local.clahe"):
        link = root / "sets" / stage / "a-01.jpg"
        assert os.readlink(link) == "../../input/a-01.jpg"
        assert link.read_bytes() == data
    copy = root / "testset-manifest.toml"
    assert copy.read_bytes() == (tmp_path / "manifest.toml").read_bytes()
    assert f"done: 1 photos (0 RAW) in {root}" in capsys.readouterr().out


def test_copies_when_hard_links_fail(
    tmp_path: Path, root: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_links(source: str, target: str) -> None:
        raise OSError("not supported")

    monkeypatch.setattr(os, "link", no_links)

    assert build(tmp_path, server, downloaded(server, "a-01")) == 0

    photo, source = root / "input" / "a-01.jpg", root / "sources" / "a-01.jpg"
    assert photo.read_bytes() == source.read_bytes()
    assert not os.path.samefile(photo, source)


def valid() -> list[dict[str, Any]]:
    """Two valid entries: a download and a photo derived from it."""
    server = Server()
    return [downloaded(server, "a-01"), derived("d-01", "a-01", [{"op": "gauss", "sigma": 2.0}])]


def changed(index: int, remove: str = "", **values: Any) -> list[dict[str, Any]]:
    photos = valid()
    photos[index].update(values)
    photos[index].pop(remove, None)
    return photos


INVALID = {
    "id with a path": (changed(0, id="../a-01", file="../a-01.jpg"), "id"),
    "hidden id": (changed(0, id=".a", file=".a.jpg"), "id"),
    "file with a path": (changed(0, file="x/a-01.jpg"), "file"),
    "stem is not the id": (changed(0, file="other.jpg"), "stem"),
    "stage with a path": (changed(0, stages=["../up"]), "stage"),
    "stages not a list": (changed(0, stages="cull"), "stages"),
    "duplicate id": (changed(1, id="A-01", file="A-01.jpg"), "duplicate"),
    "no purpose": (changed(0, remove="purpose"), "purpose"),
    "no expect": (changed(1, remove="expect"), "expect"),
    "input not a bool": (changed(0, input="no"), "input"),
    "url not https": (changed(0, url="http://photos.example.org/a.jpg"), "https"),
    "short sha256": (changed(0, sha256="ab12"), "sha256"),
    "no size": (changed(0, remove="size"), "size"),
    "size zero": (changed(0, size=0), "size"),
    "size not an integer": (changed(0, size="10"), "size"),
    "size over 200 MB": (changed(0, size=200_000_001), "size"),
    "no page": (changed(0, remove="page"), "page"),
    "no license": (changed(0, remove="license"), "license"),
    "no license_url": (changed(0, remove="license_url"), "license_url"),
    "no author": (changed(0, remove="author"), "author"),
    "empty title": (changed(0, title=""), "title"),
    "title not a text": (changed(0, title=5), "title"),
    "empty camera": (changed(0, camera=""), "camera"),
    "camera not a text": (changed(1, camera=["A7"]), "camera"),
    "page not https": (changed(0, page="http://photos.example.org/a"), "page"),
    "license_url not https": (changed(0, license_url="javascript:alert(1)"), "license_url"),
    **{
        f"{field} with {char!r}": (changed(0, **{field: f"https://example.org/a{char}b"}), field)
        for field in ("page", "license_url")
        for char in ("\n", "\t", "\x1b", "\u2028", "\u200b", "<", ">", "|")
    },
    "url and from": (changed(0, **{"from": "a-01"}), "exactly one"),
    "neither url nor from": (changed(0, remove="url"), "exactly one"),
    "from nothing": (changed(1, **{"from": "a-99"}), "a-99"),
    "from a derived photo": (changed(1, **{"from": "d-01"}), "d-01"),
    "no ops": (changed(1, remove="ops"), "ops"),
    "unknown op": (changed(1, ops=[{"op": "sharpen"}]), "sharpen"),
    "missing op value": (changed(1, ops=[{"op": "gauss"}]), "gauss"),
    "unknown op value": (changed(1, ops=[{"op": "ev", "ev": 1, "gain": 2}]), "ev"),
    "op value not a number": (changed(1, ops=[{"op": "ev", "ev": "1"}]), "ev"),
    "motion length not whole": (
        changed(1, ops=[{"op": "motion", "length": 4.5, "angle": 0}]),
        "length",
    ),
    "crop box of three": (changed(1, ops=[{"op": "crop", "box": [0, 0, 1]}]), "crop"),
    "value not finite": (changed(1, ops=[{"op": "rotate", "deg": float("nan")}]), "finite"),
    "value infinite": (changed(1, ops=[{"op": "gauss", "sigma": float("inf")}]), "finite"),
    "motion length zero": (changed(1, ops=[{"op": "motion", "length": 0, "angle": 0}]), "length"),
    "motion length too long": (
        changed(1, ops=[{"op": "motion", "length": 1001, "angle": 0}]),
        "length",
    ),
    "scale zero": (changed(1, ops=[{"op": "resize", "scale": 0}]), "scale"),
    "scale over 4": (changed(1, ops=[{"op": "resize", "scale": 4.1}]), "scale"),
    "quality zero": (changed(1, ops=[{"op": "jpeg_quality", "quality": 0}]), "quality"),
    "quality over 100": (changed(1, ops=[{"op": "jpeg_quality", "quality": 101}]), "quality"),
    "crop outside": (changed(1, ops=[{"op": "crop", "box": [0, 0, 1.1, 1]}]), "box"),
    "crop negative": (changed(1, ops=[{"op": "crop", "box": [-0.1, 0, 1, 1]}]), "box"),
    "crop without width": (changed(1, ops=[{"op": "crop", "box": [0.5, 0, 0.5, 1]}]), "box"),
    "crop upside down": (changed(1, ops=[{"op": "crop", "box": [0, 0.6, 1, 0.4]}]), "box"),
    "derived file not a JPEG": (changed(1, file="d-01.png"), "JPEG"),
    "time on a RAW": (changed(0, file="a-01.ARW", time="2026:01:02 03:04:05"), "JPEG"),
    "time in another format": (changed(0, time="2026-01-02 03:04:05"), "time"),
    "impossible time": (changed(0, time="2026:13:02 03:04:05"), "time"),
}


@pytest.mark.parametrize(("photos", "word"), INVALID.values(), ids=INVALID.keys())
def test_invalid_manifest_is_refused(
    tmp_path: Path, photos: list[dict[str, Any]], word: str
) -> None:
    with pytest.raises(ValueError, match=word):
        build_testset.load(write_manifest(tmp_path / "m.toml", *photos))


def test_load_returns_the_entries(tmp_path: Path) -> None:
    photos = valid()
    assert build_testset.load(write_manifest(tmp_path / "m.toml", *photos)) == photos


@pytest.mark.parametrize(
    "text",
    [None, "not toml [", "", "photo = 1", "photo = [1]"],
    ids=["missing", "syntax", "empty", "not a list", "not a table"],
)
def test_unreadable_manifest_is_refused(
    tmp_path: Path, root: Path, text: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "m.toml"
    if text is not None:
        manifest.write_text(text)

    assert build_testset.main([str(root), "--manifest", str(manifest)]) == 2

    assert capsys.readouterr().err.startswith("error: ")
    assert not root.exists()


def test_invalid_manifest_writes_and_downloads_nothing(
    tmp_path: Path, root: Path, server: Server, capsys: pytest.CaptureFixture[str]
) -> None:
    good = downloaded(server, "a-01")
    bad = downloaded(server, "a-02", sha256="nope")

    assert build(tmp_path, server, good, bad) == 2

    error = capsys.readouterr().err
    assert error.startswith("error: ") and "a-02" in error and error.count("\n") == 1
    assert not root.exists()
    assert server.log == []


@pytest.mark.parametrize("content", ["a file", "a folder"])
def test_refuses_a_folder_that_is_not_a_test_set(
    tmp_path: Path, root: Path, server: Server, content: str, capsys: pytest.CaptureFixture[str]
) -> None:
    root.mkdir()
    if content == "a file":
        (root / "notes.txt").write_text("mine")
    else:
        (root / "input").mkdir()
    before = sorted(root.rglob("*"))

    assert build(tmp_path, server, downloaded(server, "a-01")) == 2

    assert "not a test set" in capsys.readouterr().err
    assert sorted(root.rglob("*")) == before
    assert server.log == []


def test_refuses_a_root_that_is_a_file(tmp_path: Path, root: Path, server: Server) -> None:
    root.write_text("mine")

    assert build(tmp_path, server, downloaded(server, "a-01")) == 2

    assert root.read_text() == "mine"


def test_builds_into_an_empty_folder_and_again(tmp_path: Path, root: Path, server: Server) -> None:
    root.mkdir()
    entry = downloaded(server, "a-01")

    assert build(tmp_path, server, entry) == 0
    assert build(tmp_path, server, entry) == 0


def busy(url: str, code: int = 429, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError(url, code, "busy", headers, None)


def test_pauses_between_downloads(tmp_path: Path, server: Server) -> None:
    photos = [downloaded(server, f"a-0{n}") for n in (1, 2, 3)]

    assert build(tmp_path, server, *photos) == 0

    first, second, third = (photo["url"] for photo in photos)
    assert server.log == [first, 20, second, 20, third]


def test_downloads_only_what_is_missing_or_wrong(
    tmp_path: Path, root: Path, server: Server
) -> None:
    photos = [downloaded(server, f"a-0{n}") for n in (1, 2, 3)]
    assert build(tmp_path, server, *photos) == 0
    (root / "sources" / "a-02.jpg").unlink()
    server.log.clear()

    assert build(tmp_path, server, *photos) == 0

    assert server.log == [photos[1]["url"]]


@pytest.mark.parametrize(
    ("code", "retry_after", "waited"),
    [
        (429, "45", 45),
        (503, "45", 45),
        (429, "0", 30),
        (429, "600", 600),
        (429, "900", 900),
        (429, None, 30),
        (429, "Mon, 28 Dec 2026 10:00:00 GMT", 30),
    ],
)
def test_waits_and_retries_when_the_server_is_busy(
    tmp_path: Path,
    server: Server,
    code: int,
    retry_after: str | None,
    waited: int,
    capsys: pytest.CaptureFixture[str],
) -> None:
    photo = downloaded(server, "a-01")
    server.errors[photo["url"]] = [busy(photo["url"], code, retry_after)]

    assert build(tmp_path, server, photo) == 0

    assert server.log == [photo["url"], waited, photo["url"]]
    assert f"server busy, waiting {waited} s" in capsys.readouterr().out


def test_counts_the_refusals_of_each_file_on_its_own(tmp_path: Path, server: Server) -> None:
    photos = [downloaded(server, f"a-0{n}") for n in (1, 2)]
    first, second = (photo["url"] for photo in photos)
    for url in (first, second):
        server.errors[url] = [busy(url), busy(url, 503)]

    assert build(tmp_path, server, *photos) == 0

    assert server.log == [first, 30, first, 60, first, 20, second, 30, second, 60, second]


def test_a_third_refusal_ends_the_downloads_from_that_host(
    tmp_path: Path, root: Path, server: Server, capsys: pytest.CaptureFixture[str]
) -> None:
    refused = downloaded(server, "a-01")
    server.errors[refused["url"]] = [busy(refused["url"]) for _ in range(3)]
    same_host = downloaded(server, "a-02")
    other_host = downloaded(server, "b-01", host="other.example.org")
    entries = [refused, same_host, other_host, derived("d-02", "a-02", [])]

    assert build(tmp_path, server, *entries) == 1

    url = refused["url"]
    assert server.log == [url, 30, url, 60, url, 20, other_host["url"]]
    assert [p.name for p in (root / "input").iterdir()] == ["b-01.jpg"]
    reason = "photos.example.org is busy, run again later"
    assert capsys.readouterr().err.splitlines() == [
        f"left out a-01: {reason}",
        f"left out a-02: {reason}",
        "left out d-02: its source a-02 was not downloaded",
    ]


def test_a_long_retry_after_ends_the_downloads_but_present_sources_are_used(
    tmp_path: Path, root: Path, server: Server, capsys: pytest.CaptureFixture[str]
) -> None:
    present = downloaded(server, "a-02")
    assert build(tmp_path, server, present) == 0
    server.log.clear()
    refused = downloaded(server, "a-01")
    server.errors[refused["url"]] = [busy(refused["url"], retry_after="901")]
    missing = downloaded(server, "a-03")

    assert build(tmp_path, server, refused, present, missing) == 1

    assert server.log == [refused["url"]]
    assert [p.name for p in (root / "input").iterdir()] == ["a-02.jpg"]
    err = capsys.readouterr().err
    assert "left out a-01: photos.example.org is busy" in err
    assert "left out a-03: photos.example.org is busy" in err
    assert "a-02" not in err


def picture(pixels: np.ndarray, orientation: int | None = None) -> bytes:
    """A JPEG of the given pixels, stored (almost) without loss."""
    exif = Image.Exif()
    if orientation:
        exif[ExifTags.Base.Orientation] = orientation
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, "JPEG", quality=100, subsampling=0, exif=exif)
    return out.getvalue()


def split_picture(axis: int) -> np.ndarray:
    """300x400 grey: the first half dark, the second light (axis 0: top and bottom)."""
    pixels = np.full((300, 400, 3), 40, dtype=np.uint8)
    if axis == 0:
        pixels[150:] = 210
    else:
        pixels[:, 200:] = 210
    return pixels


def derive(tmp_path: Path, server: Server, source: bytes, *ops: dict[str, Any]) -> np.ndarray:
    """The pixels of a photo derived from `source` with `ops`."""
    entries = [downloaded(server, "src", source, input=False), derived("d-01", "src", list(ops))]
    assert build(tmp_path, server, *entries) == 0
    return np.asarray(Image.open(tmp_path / "set" / "input" / "d-01.jpg"), dtype=int)


@pytest.mark.parametrize(("ev", "grey"), [(-1.0, 92), (1.0, 176)])
def test_ev_changes_the_exposure_in_linear_light(
    tmp_path: Path, server: Server, ev: float, grey: int
) -> None:
    source = picture(np.full((30, 40, 3), 128, dtype=np.uint8))

    pixels = derive(tmp_path, server, source, {"op": "ev", "ev": ev})

    assert np.abs(pixels - grey).max() <= 1


def test_crop_and_resize_apply_in_order(tmp_path: Path, server: Server) -> None:
    ops = [{"op": "crop", "box": [0.0, 0.0, 0.5, 1.0]}, {"op": "resize", "scale": 0.5}]

    pixels = derive(tmp_path, server, picture(split_picture(axis=1)), *ops)

    assert pixels.shape == (150, 100, 3)
    assert np.abs(pixels - 40).max() <= 3  # the dark left half only


def test_rotate_turns_counter_clockwise_and_crops_the_corners(
    tmp_path: Path, server: Server
) -> None:
    pixels = derive(tmp_path, server, picture(split_picture(axis=0)), {"op": "rotate", "deg": 3})

    assert pixels.shape == (280, 374, 3)
    left_edge = int(np.argmax(pixels[:, 5, 0] > 125))
    right_edge = int(np.argmax(pixels[:, -6, 0] > 125))
    assert 15 <= left_edge - right_edge <= 23  # tan(3 deg) over 363 px: the line rises 19 px
    corners = pixels[[0, 0, -1, -1], [0, -1, 0, -1]]
    assert corners.min() >= 30  # no black corners left by the rotation


def test_gauss_blurs(tmp_path: Path, server: Server) -> None:
    pixels = derive(tmp_path, server, picture(split_picture(axis=1)), {"op": "gauss", "sigma": 8})

    assert 80 < pixels[150, 195, 0] < 125 < pixels[150, 205, 0] < 170


def test_motion_blurs_along_its_angle(tmp_path: Path, server: Server) -> None:
    ops = {"op": "motion", "length": 41, "angle": 0.0}
    across = derive(tmp_path, server, picture(split_picture(axis=1)), ops)
    assert 80 < across[150, 195, 0] < 125

    (tmp_path / "set" / "sources" / "src.jpg").unlink()
    along = derive(tmp_path, Server(), picture(split_picture(axis=0)), ops)
    assert abs(along[145, 200, 0] - 40) <= 3 and abs(along[155, 200, 0] - 210) <= 3


def test_derived_pixels_are_upright(tmp_path: Path, server: Server) -> None:
    source = picture(np.full((30, 40, 3), 128, dtype=np.uint8), orientation=6)

    assert derive(tmp_path, server, source).shape == (40, 30, 3)


@pytest.mark.parametrize(
    ("ops", "quality"), [([], 95), ([{"op": "jpeg_quality", "quality": 60}], 60)]
)
def test_derived_jpeg_quality(
    tmp_path: Path, server: Server, ops: list[dict[str, Any]], quality: int
) -> None:
    derive(tmp_path, server, jpeg(), *ops)

    reference = Image.open(io.BytesIO(picture_at(quality))).quantization
    assert Image.open(tmp_path / "set" / "input" / "d-01.jpg").quantization == reference


def picture_at(quality: int) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (16, 16)).save(out, "JPEG", quality=quality)
    return out.getvalue()


def test_derived_photo_is_in_its_sets(tmp_path: Path, root: Path, server: Server) -> None:
    source = downloaded(server, "a-01")
    entry = derived("d-01", "a-01", [], stages=["cull.duplicates"])

    assert build(tmp_path, server, source, entry) == 0

    link = root / "sets" / "cull.duplicates" / "d-01.jpg"
    assert link.read_bytes() == (root / "input" / "d-01.jpg").read_bytes()
    assert sorted(p.name for p in (root / "sources").iterdir()) == ["a-01.jpg"]


def test_a_failed_download_leaves_out_its_photos_only(
    tmp_path: Path, root: Path, server: Server, capsys: pytest.CaptureFixture[str]
) -> None:
    gone = downloaded(server, "a-01")
    server.errors[gone["url"]] = [urllib.error.HTTPError(gone["url"], 404, "gone", Message(), None)]
    wrong = downloaded(server, "a-02")
    server.files[wrong["url"]] = b"x" * wrong["size"]
    fine = downloaded(server, "a-03")
    entries = [gone, wrong, fine, derived("d-01", "a-01", []), derived("d-03", "a-03", [])]

    assert build(tmp_path, server, *entries) == 1

    assert sorted(p.name for p in (root / "input").iterdir()) == ["a-03.jpg", "d-03.jpg"]
    assert sorted(p.name for p in (root / "sets" / "cull.blur").iterdir()) == [
        "a-03.jpg",
        "d-03.jpg",
    ]
    out, err = capsys.readouterr()
    assert "done: 2 photos" in out
    lines = err.splitlines()
    assert [line.split(":")[0] for line in lines] == [
        "left out a-01",
        "left out a-02",
        "left out d-01",
    ]
    assert "404" in lines[0] and "checksum" in lines[1] and "a-01" in lines[2]


def test_a_photo_that_cannot_be_derived_is_left_out(
    tmp_path: Path, root: Path, server: Server, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = downloaded(server, "a-01", b"not a picture")
    nothing_left = {"op": "crop", "box": [0.5, 0.5, 0.501, 0.501]}  # no pixel of 64x48
    fine = downloaded(server, "a-02")
    entries = [broken, fine, derived("d-01", "a-01", []), derived("d-02", "a-02", [nothing_left])]

    assert build(tmp_path, server, *entries) == 1

    assert sorted(p.name for p in (root / "input").iterdir()) == ["a-01.jpg", "a-02.jpg"]
    err = capsys.readouterr().err
    assert "left out d-01: " in err and "left out d-02: " in err


def test_a_photo_whose_new_source_fails_does_not_keep_the_old_file(
    tmp_path: Path, root: Path, server: Server
) -> None:
    entry = downloaded(server, "a-01")
    again = derived("d-01", "a-01", [])
    assert build(tmp_path, server, entry, again) == 0
    edited = entry | {"sha256": "0" * 64}

    assert build(tmp_path, server, edited, again) == 1

    assert list((root / "input").iterdir()) == []
    assert list((root / "sets" / "cull.blur").iterdir()) == []


BASE = ExifTags.Base
CAMERA_TAGS = {BASE.Make: "SONY", BASE.Model: "ILCE-6400"}
EXPOSURE_TAGS = {
    BASE.LensModel: "E PZ 16-50mm F3.5-5.6 OSS II",
    BASE.ISOSpeedRatings: 800,
    BASE.ExposureTime: IFDRational(1, 250),
    BASE.FNumber: IFDRational(28, 10),
    BASE.FocalLength: IFDRational(35, 1),
}
TIME_TAGS = {
    BASE.DateTimeOriginal: "2020:05:06 07:08:09",
    BASE.DateTimeDigitized: "2020:05:06 07:08:09",
    BASE.SubsecTimeOriginal: "55",
    BASE.SubsecTimeDigitized: "55",
    BASE.OffsetTimeOriginal: "+02:00",
}
LATITUDE = (IFDRational(50, 1), IFDRational(3, 1), IFDRational(30, 1))


def camera_jpeg() -> bytes:
    """A photo as a camera writes it: stored sideways, with exposure, time and position."""
    exif = Image.Exif()
    exif.update(CAMERA_TAGS | {BASE.Orientation: 6, BASE.DateTime: "2020:05:06 07:08:09"})
    exif.get_ifd(ExifTags.IFD.Exif).update(EXPOSURE_TAGS | TIME_TAGS)
    exif.get_ifd(ExifTags.IFD.GPSInfo).update({1: "N", 2: LATITUDE, 7: LATITUDE, 29: "2020:05:06"})
    out = io.BytesIO()
    Image.new("RGB", (64, 48), "grey").save(out, "JPEG", exif=exif, comment=b"kept")
    return out.getvalue()


def tags_of(path: Path) -> tuple[dict[int, Any], dict[int, Any], dict[int, Any]]:
    exif = Image.open(path).getexif()
    return (
        dict(exif),
        dict(exif.get_ifd(ExifTags.IFD.Exif)),
        dict(exif.get_ifd(ExifTags.IFD.GPSInfo)),
    )


def test_derived_photo_has_the_camera_exif_and_no_capture_time(
    tmp_path: Path, root: Path, server: Server
) -> None:
    source = downloaded(server, "a-01", camera_jpeg())

    assert build(tmp_path, server, source, derived("d-01", "a-01", [])) == 0

    photo = root / "input" / "d-01.jpg"
    image, exposure, gps = tags_of(photo)
    assert image.items() >= (CAMERA_TAGS | {BASE.Orientation: 1}).items()
    assert exposure.items() >= EXPOSURE_TAGS.items()
    assert gps[1] == "N" and gps[2] == LATITUDE
    assert BASE.DateTime not in image and not TIME_TAGS.keys() & exposure.keys()
    assert 7 not in gps and 29 not in gps  # the GPS time is a capture time too
    assert read_capture_timestamp([photo]) is None
    assert Image.open(photo).size == (48, 64)


STAMP = "2026:12:06 10:00:00.50"
SECONDS = datetime(2026, 12, 6, 10, 0, 0, tzinfo=UTC).timestamp()


@pytest.mark.parametrize(("stamp", "extra"), [(STAMP, 0.5), (STAMP[:19], 0.0)])
def test_derived_photo_with_time(
    tmp_path: Path, root: Path, server: Server, stamp: str, extra: float
) -> None:
    source = downloaded(server, "a-01", camera_jpeg())
    entry = derived("d-01", "a-01", [], time=stamp)

    assert build(tmp_path, server, source, entry) == 0

    assert read_capture_timestamp([root / "input" / "d-01.jpg"]) == SECONDS + extra


def without_exif(data: bytes) -> bytes:
    """The JPEG with the Exif segment cut out."""
    start = data.index(b"Exif\0\0") - 4
    assert data[start : start + 2] == b"\xff\xe1"
    end = start + 2 + int.from_bytes(data[start + 2 : start + 4], "big")
    return data[:start] + data[end:]


def test_time_rewrites_only_the_exif_of_a_downloaded_photo(
    tmp_path: Path, root: Path, server: Server
) -> None:
    data = camera_jpeg()
    entry = downloaded(server, "a-01", data, time=STAMP)

    assert build(tmp_path, server, entry) == 0
    assert build(tmp_path, server, entry) == 0

    photo, source = root / "input" / "a-01.jpg", root / "sources" / "a-01.jpg"
    assert source.read_bytes() == data  # never written through a link
    assert not os.path.samefile(photo, source)
    assert without_exif(photo.read_bytes()) == without_exif(data)
    assert read_capture_timestamp([photo]) == SECONDS + 0.5
    image, exposure, _ = tags_of(photo)
    assert image.items() >= (CAMERA_TAGS | {BASE.Orientation: 6}).items()  # pixels as before
    assert exposure.items() >= EXPOSURE_TAGS.items()


def test_time_added_to_a_linked_photo_leaves_the_source(
    tmp_path: Path, root: Path, server: Server
) -> None:
    data = camera_jpeg()
    entry = downloaded(server, "a-01", data)
    assert build(tmp_path, server, entry) == 0

    assert build(tmp_path, server, entry | {"time": STAMP}) == 0

    assert (root / "sources" / "a-01.jpg").read_bytes() == data
    assert read_capture_timestamp([root / "input" / "a-01.jpg"]) == SECONDS + 0.5


def links(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root / "sets")) for p in (root / "sets").glob("*/*"))


def test_running_again_follows_the_edited_manifest(
    tmp_path: Path, root: Path, server: Server
) -> None:
    moved = downloaded(server, "a-01")
    source = downloaded(server, "a-02")
    changing = derived("d-01", "a-02", [])
    assert build(tmp_path, server, moved, source, changing) == 0
    (root / "sets" / "cull.blur" / "note.txt").write_text("mine")
    (root / "sets" / "old.stage").symlink_to(tmp_path)

    replaced = downloaded(server, "a-02", jpeg(7))
    moved["stages"] = ["local.sky"]
    changing["ops"] = [{"op": "resize", "scale": 0.5}]
    assert build(tmp_path, server, moved, replaced, changing) == 0

    assert links(root) == [
        "cull.blur/a-02.jpg",
        "cull.blur/d-01.jpg",
        "cull.blur/note.txt",
        "local.sky/a-01.jpg",
    ]
    assert (root / "sets" / "cull.blur" / "note.txt").read_text() == "mine"
    assert not (root / "sets" / "old.stage").is_symlink()
    assert tmp_path.is_dir()
    assert (root / "input" / "a-02.jpg").read_bytes() == jpeg(7)
    assert Image.open(root / "input" / "d-01.jpg").size == (32, 24)


@pytest.mark.parametrize("edit", ["removed", "input = false"])
def test_names_and_keeps_files_the_manifest_does_not_know(
    tmp_path: Path, root: Path, server: Server, edit: str, capsys: pytest.CaptureFixture[str]
) -> None:
    kept = downloaded(server, "a-01")
    dropped = downloaded(server, "a-02")
    assert build(tmp_path, server, kept, dropped) == 0
    (root / "input" / "mine.jpg").write_bytes(b"mine")
    entries = [kept] if edit == "removed" else [kept, dropped | {"input": False}]

    assert build(tmp_path, server, *entries) == 1

    names = sorted(p.name for p in (root / "input").iterdir())
    assert names == ["a-01.jpg", "a-02.jpg", "mine.jpg"]
    assert links(root) == ["cull.blur/a-01.jpg"]
    err = capsys.readouterr().err
    assert "a-02.jpg" in err and "mine.jpg" in err and "a-01.jpg" not in err


def test_does_not_replace_a_file_in_sets(
    tmp_path: Path, root: Path, server: Server, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = downloaded(server, "a-01")
    assert build(tmp_path, server, entry) == 0
    link = root / "sets" / "cull.blur" / "a-01.jpg"
    link.unlink()
    link.write_text("mine")

    assert build(tmp_path, server, entry) == 1

    assert link.read_text() == "mine"
    assert "cull.blur/a-01.jpg" in capsys.readouterr().err


def test_repairs_a_link_that_points_elsewhere(tmp_path: Path, root: Path, server: Server) -> None:
    entry = downloaded(server, "a-01")
    assert build(tmp_path, server, entry) == 0
    link = root / "sets" / "cull.blur" / "a-01.jpg"
    link.unlink()
    link.symlink_to(tmp_path / "manifest.toml")

    assert build(tmp_path, server, entry) == 0

    assert os.readlink(link) == "../../input/a-01.jpg"


def timed_jpeg(stamp: str) -> bytes:
    exif = Image.Exif()
    exif.get_ifd(ExifTags.IFD.Exif)[BASE.DateTimeOriginal] = stamp
    return jpeg(exif=exif)


def test_warns_about_capture_times_close_together(
    tmp_path: Path, server: Server, capsys: pytest.CaptureFixture[str]
) -> None:
    photos = [
        downloaded(server, "a-01", timed_jpeg("2020:01:01 10:00:00")),
        downloaded(server, "a-02", timed_jpeg("2020:01:01 10:00:09")),
        downloaded(server, "a-03", timed_jpeg("2020:01:01 10:00:19")),
        downloaded(server, "a-04"),
        downloaded(server, "s-01", time="2030:01:01 10:00:00.1"),
        downloaded(server, "s-02", time="2030:01:01 10:00:00.5"),
        downloaded(server, "a-05", timed_jpeg("2030:01:01 10:00:05")),
    ]

    assert build(tmp_path, server, *photos) == 0

    warnings = [line for line in capsys.readouterr().out.splitlines() if line.startswith("warning")]
    assert warnings == [
        "warning: capture times of a-01 and a-02 are 9.0 s apart",
        "warning: capture times of s-01 and a-05 are 4.9 s apart",
        "warning: capture times of s-02 and a-05 are 4.5 s apart",
    ]


def test_attribution_names_author_and_licence_of_every_photo(
    tmp_path: Path, root: Path, server: Server
) -> None:
    cc_by = "https://creativecommons.org/licenses/by/3.0/"
    first = downloaded(
        server,
        "a-01",
        title="File:Old [town] | night (2).jpg",
        license="CC BY 3.0",
        license_url=cc_by,
        author="Jane | Doe",
        page="https://photos.example.org/wiki/File:Old town (2).jpg",
    )
    second = downloaded(server, "a-02", input=False)

    assert build(tmp_path, server, first, second, derived("d-01", "a-01", [])) == 0

    lines = (root / "ATTRIBUTION.md").read_text().splitlines()
    rows = [line for line in lines if line.startswith(("| a-", "| d-"))]
    page = "<https://photos.example.org/wiki/File:Old town (2).jpg>"
    title = r"File:Old \[town\] \| night (2).jpg"
    author = r"Jane \| Doe"
    licence = f"[CC BY 3.0](<{cc_by}>)"
    cc0 = "[CC0 1.0](<https://creativecommons.org/publicdomain/zero/1.0/>)"
    assert rows == [
        f"| a-01 | [{title}]({page}) | {author} | {licence} |",
        f"| a-02 | [a-02.jpg](<https://photos.example.org/page/a-02>) | A. Photographer | {cc0} |",
        f"| d-01 | derived from a-01 (modified): [{title}]({page}) | {author} | {licence} |",
    ]


ACCEPTANCE = Path(__file__).resolve().parents[1] / "acceptance"


def test_the_shipped_manifest_is_valid_and_freely_licensed() -> None:
    photos = build_testset.load(ACCEPTANCE / "testset-manifest.toml")

    assert harness.load_expectations(ACCEPTANCE)
    downloads = [photo for photo in photos if "url" in photo]
    licences = {photo["license"] for photo in downloads}
    assert licences and all(re.fullmatch(r"CC0 1\.0|CC BY \d\.\d", item) for item in licences)
    # real values, not placeholders
    assert not [photo["id"] for photo in downloads if photo["size"] < 10_000]
    assert len({photo["sha256"].lower() for photo in downloads}) == len(downloads)


@pytest.mark.parametrize("name", ["testset-manifest.toml", "pipeline-light.toml"])
def test_shipped_files_have_no_personal_paths(name: str) -> None:
    text = (ACCEPTANCE / name).read_text()
    assert "/home/" not in text and "/Users/" not in text


def test_the_light_pipeline_loads() -> None:
    cfg = config.load_config(ACCEPTANCE / "pipeline-light.toml")

    assert config.validate(cfg, registry.Registry.from_entry_points()) == []
    steps = {step: spec.tools for step, spec in cfg.steps.items()}
    assert steps["cull"] == ("blur", "exposure", "eyes", "duplicates", "series")
    assert steps["develop"] == ("basic",)
    assert steps["local"] == ("face_light", "sky", "clahe")
    assert steps["crop"] == ("level",)
    assert not any(name.startswith("vlm") for tools in steps.values() for name in tools)


def test_a_source_only_entry_may_expect_nothing(tmp_path: Path) -> None:
    photos = changed(0, input=False, expect="")

    assert build_testset.load(write_manifest(tmp_path / "m.toml", *photos)) == photos


def test_a_source_that_cannot_be_stamped_can_still_be_derived_from(
    tmp_path: Path, root: Path, server: Server, capsys: pytest.CaptureFixture[str]
) -> None:
    png = io.BytesIO()
    Image.new("RGB", (40, 30), "grey").save(png, "PNG")  # not a JPEG despite its name
    source = downloaded(server, "a-01", png.getvalue(), time=STAMP)

    assert build(tmp_path, server, source, derived("d-01", "a-01", [])) == 1

    assert sorted(p.name for p in (root / "input").iterdir()) == ["d-01.jpg"]
    err = capsys.readouterr().err
    assert "left out a-01: not a JPEG file" in err and "d-01" not in err


def test_accepts_the_ends_of_the_ranges(tmp_path: Path) -> None:
    ops = [
        {"op": "motion", "length": 1, "angle": 0},
        {"op": "motion", "length": 1000, "angle": 0},
        {"op": "resize", "scale": 4},
        {"op": "jpeg_quality", "quality": 1},
        {"op": "jpeg_quality", "quality": 100},
        {"op": "crop", "box": [0, 0, 1, 1]},
    ]
    photos = changed(1, ops=ops)

    assert build_testset.load(write_manifest(tmp_path / "m.toml", *photos)) == photos


@pytest.mark.parametrize("name", ["input", "sets"])
@pytest.mark.parametrize("kind", ["a symlink", "a file"])
def test_refuses_input_or_sets_that_is_not_a_folder_of_its_own(
    tmp_path: Path,
    root: Path,
    server: Server,
    name: str,
    kind: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "cull.blur").mkdir(parents=True)
    (elsewhere / "a-01.jpg").write_bytes(b"mine")
    (elsewhere / "cull.blur" / "link").symlink_to(tmp_path)
    (root / "sources").mkdir(parents=True)
    if kind == "a symlink":
        (root / name).symlink_to(elsewhere)
    else:
        (root / name).write_text("mine")
    before = sorted([*root.rglob("*"), *elsewhere.rglob("*")])

    assert build(tmp_path, server, downloaded(server, "a-01")) == 2

    assert sorted([*root.rglob("*"), *elsewhere.rglob("*")]) == before
    assert (elsewhere / "a-01.jpg").read_bytes() == b"mine"
    assert server.log == []
    assert f"{name} is not a folder" in capsys.readouterr().err


def test_sources_may_be_a_symlink(tmp_path: Path, root: Path, server: Server) -> None:
    (tmp_path / "cache").mkdir()
    root.mkdir()
    (root / "sources").symlink_to(tmp_path / "cache")

    assert build(tmp_path, server, downloaded(server, "a-01")) == 0

    assert os.path.samefile(root / "input" / "a-01.jpg", tmp_path / "cache" / "a-01.jpg")


def test_an_unexpected_error_leaves_out_one_photo_only(
    tmp_path: Path, root: Path, server: Server, capsys: pytest.CaptureFixture[str]
) -> None:
    source = downloaded(server, "a-01")
    overflow = derived("d-01", "a-01", [{"op": "ev", "ev": 5000.0}])  # 2**5000 overflows
    fine = derived("d-02", "a-01", [])

    assert build(tmp_path, server, source, overflow, fine) == 1

    assert sorted(p.name for p in (root / "input").iterdir()) == ["a-01.jpg", "d-02.jpg"]
    assert "left out d-01: " in capsys.readouterr().err


@pytest.mark.parametrize("pid", ["a-01", "d-01"])
def test_a_folder_in_the_place_of_a_photo_leaves_out_that_photo(
    tmp_path: Path, root: Path, server: Server, pid: str, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "sources").mkdir(parents=True)
    (root / "input" / f"{pid}.jpg").mkdir(parents=True)
    entries = [downloaded(server, "a-01"), derived("d-01", "a-01", []), downloaded(server, "a-02")]

    assert build(tmp_path, server, *entries) == 1

    names = sorted(p.name for p in (root / "input").iterdir())
    assert names == ["a-01.jpg", "a-02.jpg", "d-01.jpg"]  # no temporary file left
    assert (root / "input" / f"{pid}.jpg").is_dir()
    assert links(root) == sorted(f"cull.blur/{name}" for name in names if name != f"{pid}.jpg")
    err = capsys.readouterr().err
    assert f"left out {pid}: " in err and "not in the manifest" not in err


def test_a_file_in_the_place_of_a_set_is_named_and_kept(
    tmp_path: Path, root: Path, server: Server, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "sources").mkdir(parents=True)
    (root / "sets").mkdir()
    (root / "sets" / "cull.blur").write_text("mine")
    both = ["cull.blur", "local.sky"]
    photos = [downloaded(server, f"a-0{n}", stages=both) for n in (1, 2)]

    assert build(tmp_path, server, *photos) == 1

    assert (root / "sets" / "cull.blur").read_text() == "mine"
    assert links(root) == ["local.sky/a-01.jpg", "local.sky/a-02.jpg"]
    err = capsys.readouterr().err
    assert err.splitlines() == ["in the way, not touched: sets/cull.blur"]


def test_control_characters_of_a_url_are_escaped_on_screen(
    tmp_path: Path, server: Server, capsys: pytest.CaptureFixture[str]
) -> None:
    url = "https://photos.example.org/\x1b[2J.jpg"
    entry = downloaded(server, "a-01", url=url)
    server.files[url] = server.files["https://photos.example.org/a-01.jpg"]

    assert build(tmp_path, server, entry) == 0

    out = capsys.readouterr().out
    assert "\x1b" not in out and r"download a-01: https://photos.example.org/\x1b[2J.jpg" in out


def test_control_characters_of_a_validation_error_are_escaped(
    tmp_path: Path, server: Server, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = downloaded(server, "a-01", id="a\x1b[2J")

    assert build(tmp_path, server, entry) == 2

    err = capsys.readouterr().err
    assert "\x1b" not in err and r"a\x1b[2J" in err


def test_attribution_escapes_html(tmp_path: Path, root: Path, server: Server) -> None:
    entry = downloaded(server, "a-01", title="<img src=x>", author="<b>")

    assert build(tmp_path, server, entry) == 0

    row = (root / "ATTRIBUTION.md").read_text().splitlines()[-1]
    assert r"[\<img src=x>](" in row and r"| \<b> |" in row


def test_a_symlinked_source_gives_a_hard_link_of_the_file(
    tmp_path: Path, root: Path, server: Server
) -> None:
    entry = downloaded(server, "a-01")
    assert build(tmp_path, server, entry) == 0
    source, photo = root / "sources" / "a-01.jpg", root / "input" / "a-01.jpg"
    source.rename(tmp_path / "elsewhere.jpg")
    source.symlink_to(tmp_path / "elsewhere.jpg")
    photo.unlink()

    assert build(tmp_path, server, entry) == 0
    assert build(tmp_path, server, entry) == 0

    assert not photo.is_symlink() and os.path.samefile(photo, tmp_path / "elsewhere.jpg")
    assert [p.name for p in (root / "input").iterdir()] == ["a-01.jpg"]


def test_sweeps_what_an_interrupted_download_left(
    tmp_path: Path, root: Path, server: Server
) -> None:
    (root / "sources").mkdir(parents=True)
    (root / "sources" / ".tmp-abcd1234").write_bytes(b"half a photo")
    (root / "sources" / "notes.txt").write_text("mine")

    assert build(tmp_path, server, downloaded(server, "a-01")) == 0

    names = sorted(p.name for p in (root / "sources").iterdir())
    assert names == ["a-01.jpg", "notes.txt"]

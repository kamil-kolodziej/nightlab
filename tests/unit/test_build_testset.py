"""The builder of the acceptance test set (no network: a fake server answers the downloads)."""

import hashlib
import io
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from tests.acceptance import build_testset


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
    Image.fromarray(pixels).save(out, "JPEG", quality=90, exif=exif or Image.Exif())
    return out.getvalue()


def downloaded(server: Server, pid: str, data: bytes | None = None, **extra: Any) -> dict[str, Any]:
    """A manifest entry of a photo that the server serves."""
    data = jpeg(len(server.files)) if data is None else data
    url = f"https://photos.example.org/{pid}.jpg"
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

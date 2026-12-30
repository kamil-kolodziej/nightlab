"""`nightlab compare`: before/after sheets and their index page."""

import json
import os
import shutil
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import unquote_to_bytes

import pytest
from PIL import Image

from nightlab.cli import main
from tests.helpers import write_config

RECORD = ".nightlab-compare.json"


def save_jpeg(path: Path, color: tuple[int, int, int] = (90, 120, 150)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 240), color).save(path, format="JPEG", quality=95)
    return path


def make_job(
    tmp_path: Path,
    originals: list[str],
    results: list[str] = [],  # noqa: B006
    last_run: dict[str, Any] | None = None,
    rejected: dict[str, Any] | None = None,
) -> Path:
    """A job made by hand; returns its output folder."""
    out = tmp_path / "out"
    imports = out / ".nightlab" / "01_import"
    imports.mkdir(parents=True)
    for name in originals:
        save_jpeg(imports / name)
    for name in results:
        save_jpeg(out / name)
    report = {"version": 2, "last_run": last_run or {}, "rejected": rejected or {}}
    write_report(out, report)
    return out


def write_report(out: Path, report: Any) -> None:
    (out / ".nightlab" / "report.json").write_text(json.dumps(report))


def rejection(reason: str, step: str = "cull", tool: str = "blur") -> dict[str, str]:
    return {"step": step, "tool": tool, "reason": reason}


def compare(out: Path, *extra: str) -> int:
    return main(["compare", "-o", str(out), *extra])


def dest_of(out: Path) -> Path:
    return out.parent / f"{out.name}-compare"


class Page(HTMLParser):
    """The links, images, tags and visible text of a page."""

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.links: list[str] = []
        self.images: list[dict[str, str | None]] = []
        self.tags: set[str] = set()
        self.text = ""
        self.sections: dict[str, str] = {}
        self._heading = False
        self._section = ""
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.add(tag)
        values = dict(attrs)
        if tag == "a":
            self.links.append(values["href"] or "")
        if tag == "img":
            self.images.append(values)
        if tag == "h2":
            self._heading, self._section = True, ""

    def handle_endtag(self, tag: str) -> None:
        if tag == "h2":
            self._heading = False
            self._section = self._section.split(" (")[0]
            self.sections[self._section] = ""

    def handle_data(self, data: str) -> None:
        self.text += data
        if self._heading:
            self._section += data
        elif self._section:
            self.sections[self._section] += data


def linked_files(page: Page, folder: Path) -> list[bytes]:
    """The files the images point at; each must exist."""
    names = [unquote_to_bytes(image["src"] or "") for image in page.images]
    for name in names:
        assert os.path.isfile(os.path.join(os.fsencode(folder), name)), name
    return names


def sheets(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.glob("*.jpg"))


def test_the_three_groups(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = make_job(
        tmp_path,
        ["done.JPG", "bad.JPG", "failed.JPG", "waiting.JPG"],
        ["done.jpg"],
        last_run={
            "started": "2026-05-17T03:00:00+02:00",
            "steps": [{"step": "develop", "tool": "basic"}],
            "errors": [{"step": "export", "photo": "failed", "message": "disk on fire"}],
        },
        rejected={"bad": rejection("blurry (sharpness 3 < 10)")},
    )
    assert compare(out) == 0
    dest = dest_of(out)
    assert sheets(dest) == ["bad.jpg", "done.jpg"]
    page = Page(dest / "index.html")
    assert linked_files(page, dest) == [b"done.jpg", b"bad.jpg"]
    assert [unquote_to_bytes(link) for link in page.links] == [b"done.jpg", b"bad.jpg"]
    assert list(page.sections) == ["Done", "Rejected", "No result"]
    assert "rejected by cull/blur: blurry (sharpness 3 < 10)" in page.sections["Rejected"]
    assert "_rejected/" in page.sections["Rejected"]
    assert "failed: export: disk on fire" in page.sections["No result"]
    assert "waiting: no file in the output folder" in page.sections["No result"]
    assert "nightlab: before/after · out" in page.text
    assert "2026-05-17T03:00:00+02:00" in page.text and "develop: basic" in page.text
    assert "1 done, 1 rejected, 2 without result" in page.text
    for image in page.images:
        assert image["loading"] == "lazy"
        with Image.open(dest / (image["src"] or "")) as sheet:
            assert (str(sheet.width), str(sheet.height)) == (image["width"], image["height"])
    assert not page.tags & {"script", "link"} and "http" not in (dest / "index.html").read_text()
    record = json.loads((dest / RECORD).read_text())
    assert sorted(record["files"]) == ["bad.jpg", "done.jpg", "index.html"]
    output = capsys.readouterr().out.splitlines()
    assert output[:2] == ["[1/2] bad.jpg", "[2/2] done.jpg"]
    assert output[2] == "1 done, 1 rejected, 2 without result"
    assert output[3] == str(dest / "index.html")


def test_after_a_real_run(tmp_path: Path) -> None:
    for name in ("A.JPG", "B.jpg"):
        save_jpeg(tmp_path / "in" / name)
    out = tmp_path / "out"
    config = write_config(tmp_path / "p.toml")
    assert main(["run", "-i", str(tmp_path / "in"), "-o", str(out), "-c", str(config)]) == 0
    assert compare(out, "-d", str(tmp_path / "sheets")) == 0
    assert sheets(tmp_path / "sheets") == ["A.jpg", "B.jpg"]

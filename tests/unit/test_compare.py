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
from PIL.TiffImagePlugin import IFDRational

from nightlab import compare as compare_module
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


# ------------------------------------------------------------------------- the destination
def snapshot(folder: Path) -> dict[str, tuple[Any, ...]]:
    """Every entry below `folder` with what a write would change."""
    found: dict[str, tuple[Any, ...]] = {}
    for root, dirs, files in os.walk(folder):
        for name in [*dirs, *files]:
            path = Path(root) / name
            info = path.lstat()
            found[str(path.relative_to(folder))] = (info.st_mode, info.st_size, info.st_mtime_ns)
    return found


def refused(tmp_path: Path, out: Path, capsys: pytest.CaptureFixture[str], dest: Path) -> str:
    """`compare` into `dest` must fail and change nothing at all."""
    before = snapshot(tmp_path)
    assert compare(out, "-d", str(dest)) == 1
    assert snapshot(tmp_path) == before
    return capsys.readouterr().err


@pytest.mark.parametrize("where", ["out", "out/sub", "out/.nightlab/01_import", "alias/x"])
def test_the_job_is_never_the_destination(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], where: str
) -> None:
    out = make_job(tmp_path, ["A.JPG"], ["A.jpg"])
    (tmp_path / "alias").symlink_to(out)
    assert "inside the output folder" in refused(tmp_path, out, capsys, tmp_path / where)


def linked_job(tmp_path: Path) -> tuple[Path, Path]:
    """A job made by `run`, which links the originals of `in/`."""
    save_jpeg(tmp_path / "in" / "A.JPG")
    out = tmp_path / "out"
    config = write_config(tmp_path / "p.toml")
    assert main(["run", "-i", str(tmp_path / "in"), "-o", str(out), "-c", str(config)]) == 0
    return tmp_path / "in", out


def test_the_input_folder_is_never_the_destination(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    photos, out = linked_job(tmp_path)
    (tmp_path / "alias").symlink_to(photos)
    assert "input folder" in refused(tmp_path, out, capsys, photos)
    assert "input folder" in refused(tmp_path, out, capsys, tmp_path / "alias")
    assert compare(out, "-d", str(photos / "sheets")) == 0  # `run` reads no subfolders


def test_a_folder_that_holds_an_original_is_never_the_destination(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = make_job(tmp_path, ["A.JPG"])
    original = save_jpeg(tmp_path / "archive" / "B.JPG")
    (out / ".nightlab" / "01_import" / "B.JPG").symlink_to(original)
    assert "originals" in refused(tmp_path, out, capsys, original.parent)


def test_a_damaged_input_record_only_warns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = make_job(tmp_path, ["A.JPG"], ["A.jpg"])
    (out / ".nightlab" / "input.json").write_text("{")
    assert compare(out) == 0
    assert "input.json" in capsys.readouterr().err


def test_a_folder_of_someone_else_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = make_job(tmp_path, ["A.JPG"], ["A.jpg"])
    other = save_jpeg(tmp_path / "other" / "A.jpg").parent
    assert "not empty" in refused(tmp_path, out, capsys, other)
    (other / RECORD).write_text('{"format": 1, "files": "A.jpg"}')
    assert "not empty" in refused(tmp_path, out, capsys, other)
    assert "not a folder" in refused(tmp_path, out, capsys, other / "A.jpg")


def test_only_files_named_in_the_record_are_replaced(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = make_job(tmp_path, ["A.JPG", "B.JPG"], ["A.jpg"])
    dest = dest_of(out)
    dest.mkdir()  # an empty folder is fine
    assert compare(out) == 0
    (dest / "notes.txt").write_text("mine")
    assert compare(out) == 0  # repeatable, and a foreign file stays

    (dest / "B.jpg").write_bytes(b"mine")
    save_jpeg(out / "B.jpg")
    assert "B.jpg" in refused(tmp_path, out, capsys, dest)

    (dest / "B.jpg").unlink()
    (out / "A.jpg").unlink()  # A has no sheet now; the old one stays ours
    assert compare(out) == 0
    assert (dest / "notes.txt").read_text() == "mine" and (dest / "A.jpg").is_file()
    assert sorted(json.loads((dest / RECORD).read_text())["files"]) == [
        "A.jpg",
        "B.jpg",
        "index.html",
    ]


def test_a_link_in_the_destination_is_replaced_not_written_through(tmp_path: Path) -> None:
    out = make_job(tmp_path, ["A.JPG"], ["A.jpg"])
    assert compare(out) == 0
    victim = tmp_path / "victim"
    victim.write_text("keep")
    sheet = dest_of(out) / "A.jpg"
    sheet.unlink()
    sheet.symlink_to(victim)
    assert compare(out) == 0
    assert victim.read_text() == "keep" and not sheet.is_symlink()
    assert sheet.stat().st_mode & 0o777 == victim.stat().st_mode & 0o777


def test_an_interrupted_compare_can_be_repeated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = make_job(tmp_path, ["A.JPG"], ["A.jpg"])

    def full(self: Image.Image, *args: Any, **kwargs: Any) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(Image.Image, "save", full)
        assert compare(out) == 1
    assert "No space left" in capsys.readouterr().err
    assert sorted(p.name for p in dest_of(out).iterdir()) == [RECORD]
    assert compare(out) == 0


# --------------------------------------------------------------------- errors and warnings
def fails(out: Path, capsys: pytest.CaptureFixture[str]) -> str:
    """`compare` must end with a clear error and write nothing."""
    before = snapshot(out.parent)
    assert compare(out) == 1
    assert snapshot(out.parent) == before
    err: str = capsys.readouterr().err
    assert err.startswith("error: ") and "Traceback" not in err
    return err


def test_not_a_job(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "out").mkdir()
    assert "no nightlab job" in fails(tmp_path / "out", capsys)


def test_no_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = make_job(tmp_path, ["A.JPG"])
    (out / ".nightlab" / "report.json").unlink()
    assert "no report.json" in fails(out, capsys)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{",
        "[1]",
        '{"version": 2}',
        '{"last_run": 3}',
        '{"last_run": {}, "rejected": {"A": 1}}',
        "[" * 100_000,
    ],
)
def test_a_report_that_cannot_be_used(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str
) -> None:
    out = make_job(tmp_path, ["A.JPG"])
    (out / ".nightlab" / "report.json").write_text(content)
    assert "report.json" in fails(out, capsys)


def test_no_photos(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = make_job(tmp_path, [])
    assert "no photos in 01_import" in fails(out, capsys)
    (out / ".nightlab" / "01_import").rmdir()
    assert "no photos in 01_import" in fails(out, capsys)
    assert not (out / ".nightlab" / "01_import").exists()


def test_a_report_with_strange_parts_still_works(tmp_path: Path) -> None:
    out = make_job(
        tmp_path,
        ["A.JPG", "B.JPG"],
        ["A.jpg"],
        last_run={
            "errors": [1, {"photo": ["x"]}, {"photo": "B", "step": 2, "message": None}],
            "steps": {"a": 1},
            "applied": {"A": {"develop": {"basic": "?"}}},
            "hints": "none",
        },
    )
    assert compare(out) == 0


def test_one_bad_photo_does_not_stop_the_rest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = make_job(tmp_path, ["A.JPG", "B.JPG", "C.JPG"], ["B.jpg", "C.jpg"])
    imports = out / ".nightlab" / "01_import"
    (imports / "A.JPG").unlink()
    (imports / "A.JPG").symlink_to(tmp_path / "gone.jpg")
    save_jpeg(out / "A.jpg")
    (out / "B.jpg").write_bytes(b"not a picture")
    assert compare(out) == 1
    err = capsys.readouterr().err
    assert "A: A.JPG is missing" in err and "B: " in err and "C: " not in err
    dest = dest_of(out)
    assert sheets(dest) == ["A.jpg", "B.jpg", "C.jpg"]
    assert len(linked_files(Page(dest / "index.html"), dest)) == 3


def test_a_rejected_photo_whose_original_is_unreadable(tmp_path: Path) -> None:
    out = make_job(tmp_path, ["A.JPG"], rejected={"A": rejection("blurry")})
    (out / ".nightlab" / "01_import" / "A.JPG").write_bytes(b"broken")
    assert compare(out) == 1
    assert sheets(dest_of(out)) == ["A.jpg"]


@pytest.mark.parametrize("last_run", [{"interrupted": True}, {"stopped": "disk full"}])
def test_a_run_that_did_not_finish_is_noted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], last_run: dict[str, Any]
) -> None:
    out = make_job(tmp_path, ["A.JPG"], ["A.jpg"], last_run=last_run)
    assert compare(out) == 0
    assert "did not finish" in capsys.readouterr().err
    assert "did not finish" in Page(dest_of(out) / "index.html").text


def test_a_finished_run_has_no_note(tmp_path: Path) -> None:
    out = make_job(tmp_path, ["A.JPG"], ["A.jpg"])
    assert compare(out) == 0
    assert "did not finish" not in Page(dest_of(out) / "index.html").text


# ------------------------------------------------------------------------ hostile content
def test_hostile_names_work(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    stems = ["a#b", "c?d", "e%20f", "g h", "i\"j'k", "<script>", "l&amp;m", "n:o", "p\x1bq"]
    stems.append(os.fsdecode(b"zz\xff\xfe"))  # not UTF-8
    names = [f"{stem}.JPG" for stem in stems]
    out = make_job(
        tmp_path,
        names,
        [f"{stem}.jpg" for stem in stems[1:]],
        rejected={stems[0]: rejection("no")},
    )
    assert compare(out) == 0
    dest = dest_of(out)
    page = Page(dest / "index.html")
    assert sorted(linked_files(page, dest)) == sorted(os.fsencode(f"{s}.jpg") for s in stems)
    assert "script" not in page.tags
    assert "p\\x1bq" in page.text and "zz\\udcff\\udcfe" in page.text
    assert "\x1b" not in capsys.readouterr().out
    assert compare(out) == 0  # the record holds such names too


def test_no_tag_comes_from_the_report_or_the_exif(tmp_path: Path) -> None:
    evil = '"><script>alert(1)</script>\x1b'
    out = make_job(
        tmp_path,
        ["A.JPG", "B.JPG", "C.JPG"],
        ["A.jpg"],
        last_run={
            "started": evil,
            "steps": [{"step": evil, "tool": evil}],
            "errors": [{"step": evil, "photo": "C", "message": evil}],
            "applied": {"A": {"develop": {evil: {evil: evil}}}},
            "hints": [{"photo": "A", "step": evil, "tool": evil, "text": evil}],
        },
        rejected={"B": rejection(evil, evil, evil)},
    )
    exif = Image.Exif()
    exif[271] = evil  # Make
    exif[272] = "x" * 5000  # Model
    Image.new("RGB", (32, 24)).save(out / ".nightlab" / "01_import" / "A.JPG", exif=exif)
    assert compare(out) == 0
    page = Page(dest_of(out) / "index.html")
    assert "script" not in page.tags and "\x1b" not in page.text


# ------------------------------------------------------------------- read only and limits
def test_the_job_and_the_photos_are_only_read(tmp_path: Path) -> None:
    photos, out = linked_job(tmp_path)
    shutil.rmtree(out / ".nightlab" / "04_local")  # not recreated
    (out / ".nightlab" / "run.lock").unlink()
    before = snapshot(out), snapshot(photos)
    assert compare(out) == 0
    assert (snapshot(out), snapshot(photos)) == before


def test_a_fifo_does_not_hang_it(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = make_job(tmp_path, ["A.JPG", "B.JPG"], ["A.jpg"])
    os.mkfifo(out / "B.jpg")
    os.mkfifo(out / ".nightlab" / "01_import" / "A.ARW")
    assert compare(out) == 1
    assert "B: B.jpg is not a regular file" in capsys.readouterr().err


def test_a_panel_holds_a_limited_number_of_lines(tmp_path: Path) -> None:
    def height(tools: int) -> int:
        applied = {"develop": {f"tool{n}": {"note": "word " * 200} for n in range(tools)}}
        out = make_job(tmp_path / str(tools), ["A.JPG"], ["A.jpg"], {"applied": {"A": applied}})
        assert compare(out) == 0
        with Image.open(dest_of(out) / "A.jpg") as sheet:
            return sheet.height

    assert height(20) == height(200) < 2800


def test_exif_values_with_a_zero_denominator(tmp_path: Path) -> None:
    out = make_job(tmp_path, ["A.JPG"], ["A.jpg"])
    exif = Image.Exif()
    photo = exif.get_ifd(0x8769)
    photo[37380] = IFDRational(0, 0)  # exposure bias
    photo[33437] = IFDRational(1, 0)  # f-number
    Image.new("RGB", (32, 24)).save(out / ".nightlab" / "01_import" / "A.JPG", exif=exif)
    assert compare(out) == 0
    assert sheets(dest_of(out)) == ["A.jpg"]


def test_a_photo_whose_text_cannot_be_made_does_not_stop_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = make_job(tmp_path, ["A.JPG", "B.JPG"], ["A.jpg", "B.jpg"])
    real = compare_module.read_metadata

    def read(paths: list[Path]) -> Any:
        if paths[0].stem == "A":
            raise RuntimeError("strange metadata")
        return real(paths)

    monkeypatch.setattr(compare_module, "read_metadata", read)
    assert compare(out) == 1
    err = capsys.readouterr().err
    assert "A: strange metadata" in err and "B: " not in err
    assert sheets(dest_of(out)) == ["A.jpg", "B.jpg"]


def test_the_real_folder_of_a_linked_job_is_never_the_destination(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = make_job(tmp_path, ["A.JPG"], ["A.jpg"])
    disk = tmp_path / "disk"
    (out / ".nightlab").rename(disk)
    (out / ".nightlab").symlink_to(disk)
    assert "inside the output folder" in refused(tmp_path, out, capsys, disk / "sheets")
    assert "inside the output folder" in refused(tmp_path, out, capsys, disk)


def test_the_result_with_the_exact_name_wins(tmp_path: Path) -> None:
    out = make_job(tmp_path, ["IMG.JPG"], ["IMG.jpg"])
    (out / "img.tif").write_bytes(b"not a picture")  # the user's own file
    assert compare(out) == 0


def test_a_result_in_another_letter_case_still_counts(tmp_path: Path) -> None:
    out = make_job(tmp_path, ["IMG.JPG"], ["img.jpg"])
    assert compare(out) == 0
    assert "1 done" in Page(dest_of(out) / "index.html").text

"""Import option `rename = "date"`."""

import logging
from pathlib import Path

import pytest

from nightlab.cli import main
from nightlab.config import load_config
from nightlab.job import JobError, create_job
from nightlab.steps import STEP_FOLDERS
from tests.conftest import make_source_jpeg
from tests.fakes import make_registry
from tests.helpers import write_config

NAMES = {"link", "copy"}


def raw_with_date(path: Path, taken: str) -> Path:
    """A file that the metadata reader treats like a camera RAW with this DateTimeOriginal."""
    return make_source_jpeg(path, taken=taken)


def job_for(tmp_path: Path, inp: Path, tool: str, rename: str | None = "date") -> Path:
    extra = f'\n[options.{tool}]\nrename = "{rename}"\n' if rename else ""
    config = write_config(tmp_path / "c.toml", extra=extra, import_tool=tool)
    out = tmp_path / "out"
    create_job(out, inp, config, load_config(config), make_registry())
    return out / ".nightlab" / STEP_FOLDERS["import"]


def names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


@pytest.mark.parametrize("tool", sorted(NAMES))
def test_pair_gets_one_new_stem_from_the_raw(tmp_path: Path, tool: str) -> None:
    inp = tmp_path / "in"
    inp.mkdir()
    raw_with_date(inp / "DSC001.ARW", "2026:03:04 10:20:30")
    make_source_jpeg(inp / "DSC001.JPG", taken="2026:03:04 10:20:39")  # the JPEG says :39
    imported = job_for(tmp_path, inp, tool)
    assert names(imported) == ["20260304-102030-DSC001.ARW", "20260304-102030-DSC001.JPG"]
    assert all(p.is_symlink() == (tool == "link") for p in imported.iterdir())


def test_without_a_raw_the_jpeg_date_is_used(tmp_path: Path) -> None:
    inp = tmp_path / "in"
    inp.mkdir()
    make_source_jpeg(inp / "P1.JPG", taken="2025:12:31 23:59:58")
    assert names(job_for(tmp_path, inp, "copy")) == ["20251231-235958-P1.JPG"]


def test_missing_date_keeps_the_name_and_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    inp = tmp_path / "in"
    inp.mkdir()
    (inp / "NODATE.JPG").write_bytes(b"not really a jpeg")
    make_source_jpeg(inp / "OK.JPG", taken="2026:01:02 03:04:05")
    with caplog.at_level(logging.WARNING):
        imported = job_for(tmp_path, inp, "link")
    assert names(imported) == ["20260102-030405-OK.JPG", "NODATE.JPG"]
    assert "NODATE" in caplog.text and "no capture date" in caplog.text


def test_default_keeps_names(tmp_path: Path) -> None:
    inp = tmp_path / "in"
    inp.mkdir()
    make_source_jpeg(inp / "P1.JPG")
    assert names(job_for(tmp_path, inp, "link", rename=None)) == ["P1.JPG"]
    (tmp_path / "x").mkdir()
    assert names(job_for(tmp_path / "x", inp, "link", rename="none")) == ["P1.JPG"]


def test_name_collision_aborts_job_creation(tmp_path: Path) -> None:
    inp = tmp_path / "in"
    inp.mkdir()
    make_source_jpeg(inp / "A.JPG", taken="2026:01:02 03:04:05")
    (inp / "20260102-030405-A.JPG").write_bytes(b"no date in here")  # keeps this very name
    with pytest.raises(JobError, match="same name"):
        job_for(tmp_path, inp, "link")
    out = tmp_path / "out"
    assert not out.exists() or not (out / ".nightlab").exists()


def test_collision_through_the_cli_leaves_nothing_behind(tmp_path: Path) -> None:
    inp = tmp_path / "in"
    inp.mkdir()
    make_source_jpeg(inp / "A.JPG", taken="2026:01:02 03:04:05")
    (inp / "20260102-030405-A.JPG").write_bytes(b"no date in here")
    config = write_config(
        tmp_path / "c.toml", extra='\n[options.link]\nrename = "date"\n', import_tool="link"
    )
    out = tmp_path / "out"
    assert main(["run", "--input", str(inp), "--output", str(out), "--config", str(config)]) == 1
    assert not (out / ".nightlab").exists()


def test_option_validation() -> None:
    from nightlab.tools.importers import CopyImport, LinkImport

    for tool in (LinkImport(), CopyImport()):
        assert tool.validate_options({"rename": "date"}) == []
        assert tool.validate_options({"rename": "none"}) == []
        assert tool.validate_options({"rename": "time"}) and tool.validate_options({"x": 1})


def test_renamed_photos_flow_through_the_run(tmp_path: Path) -> None:
    inp = tmp_path / "in"
    inp.mkdir()
    make_source_jpeg(inp / "A.JPG", orientation=1, size=(160, 120), textured=True,
                     taken="2026:01:02 03:04:05")  # fmt: skip
    config = write_config(
        tmp_path / "c.toml", extra='\n[options.link]\nrename = "date"\n', import_tool="link"
    )
    out = tmp_path / "out"
    assert main(["run", "--input", str(inp), "--output", str(out), "--config", str(config)]) == 0
    assert (out / "20260102-030405-A.jpg").is_file() or (out / "20260102-030405-A.JPG").is_file()


@pytest.mark.parametrize("taken", ["0099:01:02 03:04:05", "0999:12:31 23:59:59"])
def test_year_below_1000_is_an_invalid_date(tmp_path: Path, taken: str) -> None:
    inp = tmp_path / "in"
    inp.mkdir()
    make_source_jpeg(inp / "OLD.JPG", taken=taken)
    assert names(job_for(tmp_path, inp, "copy")) == ["OLD.JPG"]


@pytest.mark.parametrize("tool", sorted(NAMES))
@pytest.mark.parametrize("pair", [("IMG_1.ARW", "img_1.arw"), ("IMG_1.ARW", "img_1.JPG")])
def test_names_that_differ_only_in_case_abort_job_creation(
    tmp_path: Path, tool: str, pair: tuple[str, str]
) -> None:
    inp = tmp_path / "in"
    inp.mkdir()
    for name in pair:
        (inp / name).write_bytes(f"content-of-{name}".encode())
    if len(list(inp.iterdir())) < 2:
        pytest.skip("the test folder is on a case-insensitive filesystem")
    with pytest.raises(JobError, match="differ only in letter case") as info:
        job_for(tmp_path, inp, tool, rename=None)
    assert all(name in str(info.value) for name in pair)
    assert not (tmp_path / "out" / ".nightlab").exists()


def test_case_only_differences_are_fine_when_renaming_separates_them(tmp_path: Path) -> None:
    inp = tmp_path / "in"
    inp.mkdir()
    raw_with_date(inp / "IMG_1.JPG", "2026:03:04 10:20:30")
    raw_with_date(inp / "img_1.jpg", "2026:03:05 10:20:30")
    folder = job_for(tmp_path, inp, "link")
    assert names(folder) == ["20260304-102030-IMG_1.JPG", "20260305-102030-img_1.jpg"]


# ------------------------------------------------- the dry run refuses the same name clashes
def clash_input(folder: Path, kind: str) -> Path:
    """An input whose files clash after the import: `rename` (same name after renaming) or
    `case` (stems that differ only in letter case)."""
    folder.mkdir(parents=True, exist_ok=True)
    if kind == "rename":
        make_source_jpeg(folder / "A.JPG", taken="2026:01:02 03:04:05")
        (folder / "20260102-030405-A.JPG").write_bytes(b"no date in here")
    else:
        for name in ("IMG_2.ARW", "img_2.JPG"):
            (folder / name).write_bytes(f"content-of-{name}".encode())
        if len(list(folder.iterdir())) < 2:
            pytest.skip("the test folder is on a case-insensitive filesystem")
    return folder


CLASH_MESSAGE = {"rename": "same name", "case": "differ only in letter case"}


@pytest.mark.parametrize("kind", ["rename", "case"])
def test_dry_run_refuses_a_name_clash_in_the_input_of_a_new_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    inp = clash_input(tmp_path / "in", kind)
    extra = '\n[options.link]\nrename = "date"\n' if kind == "rename" else ""
    config = write_config(tmp_path / "c.toml", extra=extra, import_tool="link")
    out = tmp_path / "out"
    args = ["run", "--input", str(inp), "--output", str(out), "--config", str(config)]
    assert main([*args, "--dry-run"]) == 1
    dry_err = capsys.readouterr().err
    assert CLASH_MESSAGE[kind] in dry_err
    assert not out.exists()
    assert main(args) == 1  # the real run says the same
    assert capsys.readouterr().err == dry_err


@pytest.mark.parametrize("kind", ["rename", "case"])
def test_dry_run_refuses_new_files_that_clash_only_with_each_other(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    inp = tmp_path / "in"
    inp.mkdir()
    make_source_jpeg(inp / "OLD.JPG", taken="2026:03:04 10:20:30")
    extra = '\n[options.link]\nrename = "date"\n' if kind == "rename" else ""
    config = write_config(tmp_path / "c.toml", extra=extra, import_tool="link")
    out = tmp_path / "out"
    args = ["run", "--input", str(inp), "--output", str(out), "--config", str(config)]
    assert main(args) == 0
    clash_input(inp, kind)  # the clashing files are both new
    capsys.readouterr()
    before = sorted(str(p) for p in out.rglob("*"))
    assert main([*args, "--dry-run"]) == 1
    dry_err = capsys.readouterr().err
    assert CLASH_MESSAGE[kind] in dry_err
    assert sorted(str(p) for p in out.rglob("*")) == before
    assert main(args) == 1  # the real run says the same
    assert capsys.readouterr().err == dry_err

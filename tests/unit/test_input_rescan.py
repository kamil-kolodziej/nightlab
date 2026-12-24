"""Every run of an existing job imports the photos added to its input folder (DOC-9)."""

import json
import os
from pathlib import Path
from typing import Any

import pytest

from nightlab import job as job_module
from nightlab.cli import main
from nightlab.photos import supported_files
from nightlab.registry import Registry
from nightlab.tools.importers import CopyImport
from tests.conftest import make_source_jpeg
from tests.fakes import make_registry
from tests.helpers import make_input, write_config


@pytest.fixture(autouse=True)
def fake_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Registry, "from_entry_points", classmethod(lambda cls: make_registry()))


def delivered(out: Path) -> list[str]:
    return sorted(p.name for p in out.iterdir() if not p.name.startswith("."))


def imported(out: Path) -> list[str]:
    return sorted(p.name for p in (out / ".nightlab" / "01_import").iterdir())


def new_of(out: Path, step: str) -> Any:
    report = json.loads((out / ".nightlab" / "report.json").read_text())
    return next(s["new"] for s in report["last_run"]["steps"] if s["step"] == step)


def first_run(tmp_path: Path, names: list[str], extra: str = "", **steps: str) -> tuple[Path, Path]:
    inp = make_input(tmp_path / "in", names)
    out = tmp_path / "out"
    cfg = write_config(tmp_path / "c.toml", extra, **steps)
    assert main(["run", "--input", str(inp), "--output", str(out), "--config", str(cfg)]) == 0
    return inp, out


def record_of(out: Path) -> list[str]:
    return sorted(json.loads((out / ".nightlab" / "input.json").read_text())["files"])


def test_a_file_added_while_the_job_is_created_is_imported_once_and_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inp = make_input(tmp_path / "in", ["A.JPG"])
    real = job_module.supported_files

    def list_then_sync(folder: Path) -> list[Path]:
        files = real(folder)
        if not (inp / "B.JPG").exists():
            make_input(inp, ["B.JPG"])  # synced in just after nightlab listed the folder
        return files

    monkeypatch.setattr(job_module, "supported_files", list_then_sync)
    out = tmp_path / "out"
    cfg = write_config(tmp_path / "c.toml")
    assert main(["run", "--input", str(inp), "--output", str(out), "--config", str(cfg)]) == 0
    assert record_of(out) == imported(out)  # every imported file is recorded
    assert main(["run", "--output", str(out)]) == 0
    assert imported(out) == record_of(out) == ["A.JPG", "B.JPG"]
    assert delivered(out) == ["A.JPG", "B.JPG"]


def test_warnings_of_the_input_rescan_are_in_the_report(tmp_path: Path) -> None:
    inp, out = first_run(tmp_path, ["A.JPG"])
    (inp / "A.ARW").write_bytes(b"raw of a photo already in the job")
    assert main(["run", "--output", str(out)]) == 0
    report = json.loads((out / ".nightlab" / "report.json").read_text())
    warnings = report["last_run"]["warnings"]
    assert [w for w in warnings if "already in the job" in w] == [
        "A.ARW: photo A is already in the job; this new file is not imported"
    ]
    # nothing new on the next run: the warning does not come back
    assert main(["run", "--output", str(out)]) == 0
    report = json.loads((out / ".nightlab" / "report.json").read_text())
    assert report["last_run"]["warnings"] == []


class WholeFolderImport:
    """An import tool of the older interface: no `imports_selected`, no `only`."""

    name = "whole_folder"
    steps = frozenset({"import"})
    needs_input = True

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return []

    def run_import(self, input_dir: Path, import_dir: Path, ctx: Any) -> list[Path]:
        created = []
        for source in supported_files(input_dir):
            os.symlink(source.resolve(), import_dir / source.name)
            created.append(import_dir / source.name)
        return created


def test_an_import_tool_without_only_still_imports_the_whole_folder_at_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = make_registry(WholeFolderImport)
    monkeypatch.setattr(Registry, "from_entry_points", classmethod(lambda cls: registry))
    _, out = first_run(tmp_path, ["A.JPG", "B.JPG"], import_tool="whole_folder")
    assert imported(out) == record_of(out) == ["A.JPG", "B.JPG"]


# ------------------------------------------------------------------ C1: the rescan
@pytest.mark.parametrize("tool", ["link", "copy"])
def test_photos_added_to_the_input_are_imported_and_delivered(tmp_path: Path, tool: str) -> None:
    inp, out = first_run(tmp_path, ["A.JPG"], import_tool=tool)
    make_input(inp, ["B.JPG"])
    assert main(["run", "--output", str(out)]) == 0
    assert delivered(out) == ["A.JPG", "B.JPG"]
    assert new_of(out, "deliver") == 1
    assert (out / ".nightlab" / "01_import" / "B.JPG").is_symlink() == (tool == "link")


def test_the_same_input_given_again_imports_without_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp, out = first_run(tmp_path, ["A.JPG"])
    make_input(inp, ["B.JPG"])
    capsys.readouterr()
    assert main(["run", "--input", str(inp), "--output", str(out)]) == 0
    assert delivered(out) == ["A.JPG", "B.JPG"]
    assert "WARNING" not in capsys.readouterr().err


def test_a_cleaned_job_imports_only_the_new_photos(tmp_path: Path) -> None:
    inp, out = first_run(tmp_path, ["P1.JPG", "P2.JPG"], cull="reject_odd")
    assert delivered(out) == ["P2.JPG"]  # P1 was rejected
    assert main(["clean", "--output", str(out), "--yes"]) == 0
    make_input(inp, ["P4.JPG"])
    assert main(["run", "--output", str(out)]) == 0
    assert imported(out) == ["P4.JPG"]  # neither the delivered P2 nor the rejected P1
    assert delivered(out) == ["P2.JPG", "P4.JPG"]
    assert new_of(out, "cull") == 1


def test_a_photo_removed_from_the_import_folder_stays_out(tmp_path: Path) -> None:
    inp, out = first_run(tmp_path, ["P1.JPG", "P2.JPG"], cull="manual")
    (out / ".nightlab" / "01_import" / "P2.JPG").unlink()  # the user drops P2 from the job
    make_input(inp, ["P4.JPG"])
    assert main(["run", "--output", str(out)]) == 0
    assert imported(out) == ["P1.JPG", "P4.JPG"]


def test_a_new_file_of_a_photo_already_in_the_job_is_not_imported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp, out = first_run(tmp_path, ["A.JPG"])
    make_input(inp, ["A.ARW", "B.JPG"])
    capsys.readouterr()
    assert main(["run", "--output", str(out)]) == 0
    assert imported(out) == ["A.JPG", "B.JPG"]
    assert "A.ARW" in capsys.readouterr().err
    assert main(["run", "--output", str(out)]) == 0
    assert "A.ARW" not in capsys.readouterr().err  # reported once


def test_new_files_of_the_same_kind_for_one_photo_stop_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp, out = first_run(tmp_path, ["A.JPG"])
    make_input(inp, ["B.ARW", "B.DNG", "C.JPG"])
    capsys.readouterr()
    assert main(["run", "--output", str(out)]) == 1
    assert "several files of the same kind" in capsys.readouterr().err
    assert imported(out) == ["A.JPG"]


def test_new_files_whose_names_differ_only_in_case_stop_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp, out = first_run(tmp_path, ["A.JPG"])
    for name in ("IMG_1.ARW", "img_1.arw"):
        (inp / name).write_bytes(f"content-of-{name}".encode())
    if len(list(inp.glob("*_1.*"))) < 2:
        pytest.skip("the test folder is on a case-insensitive filesystem")
    capsys.readouterr()
    assert main(["run", "--output", str(out)]) == 1
    assert "differ only in letter case" in capsys.readouterr().err
    assert imported(out) == ["A.JPG"]


def test_a_new_file_whose_name_differs_only_in_case_from_a_photo_in_the_job_stops_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp, out = first_run(tmp_path, ["IMG_1.JPG"])
    record = (out / ".nightlab" / "input.json").read_bytes()
    make_input(inp, ["img_1.ARW", "B.JPG"])
    capsys.readouterr()
    assert main(["run", "--output", str(out)]) == 1
    err = capsys.readouterr().err
    assert "differ only in letter case" in err
    assert "img_1.ARW" in err and "IMG_1.JPG" in err
    assert imported(out) == ["IMG_1.JPG"]  # nothing imported, not even B
    assert (out / ".nightlab" / "input.json").read_bytes() == record
    assert main(["run", "--output", str(out), "--dry-run"]) == 1  # a dry run refuses too
    assert "differ only in letter case" in capsys.readouterr().err


def test_new_photos_are_renamed_by_date_too(tmp_path: Path) -> None:
    inp = tmp_path / "in"
    inp.mkdir()
    make_source_jpeg(inp / "A.JPG", taken="2026:01:02 03:04:05")
    out = tmp_path / "out"
    cfg = write_config(tmp_path / "c.toml", '\n[options.link]\nrename = "date"\n')
    assert main(["run", "--input", str(inp), "--output", str(out), "--config", str(cfg)]) == 0
    make_source_jpeg(inp / "B.JPG", taken="2026:01:03 04:05:06")
    assert main(["run", "--output", str(out)]) == 0
    assert imported(out) == ["20260102-030405-A.JPG", "20260103-040506-B.JPG"]


def test_a_failed_import_leaves_nothing_behind_and_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inp, out = first_run(tmp_path, ["A.JPG"], import_tool="copy")
    make_input(inp, ["B.JPG", "C.JPG"])
    original = CopyImport._transfer

    def flaky(self: CopyImport, source: Path, target: Path) -> None:
        if source.name == "C.JPG":
            raise OSError("simulated read error")
        original(self, source, target)

    monkeypatch.setattr(CopyImport, "_transfer", flaky)
    assert main(["run", "--output", str(out)]) == 1
    assert imported(out) == ["A.JPG"]
    monkeypatch.setattr(CopyImport, "_transfer", original)
    assert main(["run", "--output", str(out)]) == 0
    assert imported(out) == ["A.JPG", "B.JPG", "C.JPG"]


def test_copying_new_photos_checks_the_free_space_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    inp = make_input(tmp_path / "in", ["A.JPG"])
    out = tmp_path / "out"
    cfg = write_config(tmp_path / "c.toml", import_tool="copy")
    assert main(["run", "--input", str(inp), "--output", str(out), "--config", str(cfg)]) == 0
    make_input(inp, ["B.JPG"])
    monkeypatch.setattr("nightlab.storage.free_bytes", lambda path: 0)
    capsys.readouterr()
    assert main(["run", "--output", str(out)]) == 1
    assert "not enough disk space" in capsys.readouterr().err
    assert imported(out) == ["A.JPG"]


def test_another_input_folder_is_ignored_with_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp, out = first_run(tmp_path, ["A.JPG"])
    other = make_input(tmp_path / "other", ["X.JPG"])
    make_input(inp, ["B.JPG"])
    capsys.readouterr()
    assert main(["run", "--input", str(other), "--output", str(out)]) == 0
    err = capsys.readouterr().err
    assert "--input" in err and str(inp) in err
    assert imported(out) == ["A.JPG", "B.JPG"]


def test_a_damaged_record_imports_nothing_and_the_run_goes_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp, out = first_run(tmp_path, ["A.JPG"])
    (out / ".nightlab" / "input.json").write_text("{not json")
    make_input(inp, ["B.JPG"])
    capsys.readouterr()
    assert main(["run", "--output", str(out)]) == 0
    assert "input.json" in capsys.readouterr().err
    assert imported(out) == ["A.JPG"]


def test_input_is_still_ignored_when_the_import_step_reads_no_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    cfg = write_config(tmp_path / "c.toml", import_tool="manual")
    assert main(["run", "--output", str(out), "--config", str(cfg)]) == 0
    inp = make_input(tmp_path / "in", ["A.JPG"])
    capsys.readouterr()
    assert main(["run", "--input", str(inp), "--output", str(out)]) == 0
    assert "--input" in capsys.readouterr().err
    assert imported(out) == []


# ------------------------------------------------------- C2: where the input comes from
def test_a_missing_input_folder_is_a_warning_and_the_run_goes_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp, out = first_run(tmp_path, ["A.JPG"])
    inp.rename(tmp_path / "moved")
    capsys.readouterr()
    assert main(["run", "--output", str(out)]) == 0
    err = capsys.readouterr().err
    assert str(inp) in err and "missing" in err


def test_a_job_of_an_older_version_learns_its_input_without_importing_old_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp, out = first_run(tmp_path, ["A.JPG"])
    (out / ".nightlab" / "input.json").unlink(missing_ok=True)  # as written by nightlab 0.4.1
    make_input(inp, ["B.JPG"])  # added before the upgrade: counts as already handled
    capsys.readouterr()
    assert main(["run", "--output", str(out)]) == 0
    assert "--input" in capsys.readouterr().err  # says how to make the job learn its input
    assert main(["run", "--input", str(inp), "--output", str(out)]) == 0
    assert imported(out) == ["A.JPG"]
    make_input(inp, ["C.JPG"])
    assert main(["run", "--output", str(out)]) == 0
    assert imported(out) == ["A.JPG", "C.JPG"]


def test_the_output_folder_as_input_is_never_rescanned(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp = make_input(tmp_path / "in", ["A.JPG"])
    cfg = write_config(tmp_path / "c.toml", '\n[options.link]\nrename = "date"\n')
    assert main(["run", "--input", str(inp), "--output", str(inp), "--config", str(cfg)]) == 0
    make_input(inp, ["B.JPG"])
    capsys.readouterr()
    assert main(["run", "--output", str(inp)]) == 0
    assert "output folder" in capsys.readouterr().err
    assert imported(inp) == ["A.JPG"]


# ------------------------------------------------------------ C3: dry run and report
def test_a_dry_run_shows_the_new_photos_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp, out = first_run(tmp_path, ["A.JPG"])
    make_input(inp, ["B.JPG"])
    before = sorted((str(p), p.lstat().st_mtime_ns) for p in out.rglob("*"))
    capsys.readouterr()
    assert main(["run", "--output", str(out), "--dry-run"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert next(line for line in lines if line.startswith("import")).split()[3] == "1"
    assert next(line for line in lines if line.startswith("deliver")).split()[3] == "1"
    assert sorted((str(p), p.lstat().st_mtime_ns) for p in out.rglob("*")) == before


def test_the_report_counts_the_imported_photos(tmp_path: Path) -> None:
    inp, out = first_run(tmp_path, ["A.JPG", "A.ARW", "B.JPG"])
    assert new_of(out, "import") == 2
    make_input(inp, ["C.JPG"])
    assert main(["run", "--output", str(out)]) == 0
    assert new_of(out, "import") == 1
    assert main(["run", "--output", str(out)]) == 0
    assert new_of(out, "import") == 0


def test_the_import_count_leaves_out_files_already_in_the_import_folder(tmp_path: Path) -> None:
    inp, out = first_run(tmp_path, ["A.JPG"])
    make_input(inp, ["B.JPG", "C.JPG"])
    # B was imported by a run that was killed before it saved the record
    make_input(out / ".nightlab" / "01_import", ["B.JPG"])
    assert main(["run", "--output", str(out)]) == 0
    assert new_of(out, "import") == 1  # C only
    assert imported(out) == record_of(out) == ["A.JPG", "B.JPG", "C.JPG"]
    assert delivered(out) == ["A.JPG", "B.JPG", "C.JPG"]

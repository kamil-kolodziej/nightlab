"""Job maintenance: locking, stale temp sweep, folder repair, clean with a broken config."""

import logging
import os
import sys
from pathlib import Path

import pytest

from nightlab.clean import sweep_stale
from nightlab.cli import main
from nightlab.job import JobError, job_lock, open_job
from nightlab.steps import STEP_FOLDERS
from tests.unit.test_engine import folder, listing, make_job


def test_job_lock_blocks_second_process(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG"])
    with job_lock(job):
        assert main(["run", "--output", str(job.output)]) == 1
        assert "locked by another process" in capsys.readouterr().err
        assert main(["clean", "--output", str(job.output), "--yes"]) == 1
        assert "locked by another process" in capsys.readouterr().err
        with pytest.raises(JobError, match="locked"), job_lock(job):
            pass
    assert main(["run", "--output", str(job.output)]) == 0
    assert (job.root / "run.lock").exists()
    assert main(["clean", "--output", str(job.output), "--yes"]) == 0
    assert (job.root / "run.lock").exists()  # clean keeps it


def test_sweep_stale_temp_entries_by_name_only(tmp_path: Path) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG"])
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious.txt").write_text("x")
    stale = [
        job.root / ".tmp-deliver-ab12cd_9",
        job.root / ".report-xyz12345",
        folder(job, "develop") / ".tmp-1234abcd",
        folder(job, "local") / ".tmp-materialise-9abcdefg",
        job.output / ".nightlab.tmp-q1w2e3r4",
        job.output / ".tmp-deliver-zz00zz00",
    ]
    for path in stale:
        path.mkdir() if path.name in (
            ".tmp-1234abcd",
            ".nightlab.tmp-q1w2e3r4",
            ".tmp-deliver-ab12cd_9",
        ) else (path.write_bytes(b"junk"))
    (folder(job, "develop") / ".tmp-1234abcd" / "inner.txt").write_text("i")
    os.symlink(outside, folder(job, "crop") / ".tmp-link1234")
    keep = [
        folder(job, "develop") / ".hidden.jpg",
        job.output / ".other",
        job.output / "keep.jpg",
        job.root / "run.log",
        job.root / "run.log.2026-12-25",
    ]
    for path in keep:
        path.write_bytes(b"k")
    sweep_stale(job)
    for path in stale:
        assert not path.exists(), path
    assert not (folder(job, "crop") / ".tmp-link1234").is_symlink()
    assert (outside / "precious.txt").read_text() == "x"
    for path in keep:
        assert path.exists(), path
    assert (folder(job, "import") / "A.JPG").is_symlink()


def test_run_sweeps_stale_temp(tmp_path: Path) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG"])
    (folder(job, "develop") / ".tmp-old12345").mkdir()
    assert main(["run", "--output", str(job.output)]) == 0
    assert not (folder(job, "develop") / ".tmp-old12345").exists()


def test_open_job_recreates_missing_step_folders(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG"])
    folder(job, "style").rmdir()
    with caplog.at_level(logging.WARNING):
        reopened = open_job(job.output)
    assert folder(reopened, "style").is_dir()
    assert "05_style" in caplog.text
    for name in STEP_FOLDERS.values():
        assert (job.root / name).is_dir()


def test_open_job_refuses_step_folder_symlinked_outside(tmp_path: Path) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG"])
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    folder(job, "style").rmdir()
    os.symlink(outside, folder(job, "style"))
    with pytest.raises(JobError, match="05_style"):
        open_job(job.output)
    assert list(outside.iterdir()) == []


def test_clean_with_broken_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG"], import_tool="copy")
    job.config_path.write_text("[steps\n")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert main(["clean", "--output", str(job.output)]) == 1  # regular files, no --yes
    err = capsys.readouterr().err
    assert "waiting" in err and "regular" in err
    assert (folder(job, "import") / "A.JPG").exists()
    assert main(["clean", "--output", str(job.output), "--yes"]) == 0
    assert listing(folder(job, "import")) == []


def test_clean_with_a_config_that_is_not_utf8(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG"], import_tool="copy")
    job.config_path.write_bytes(b"\xff\xfe")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert main(["clean", "--output", str(job.output), "--yes"]) == 0
    assert "UTF-8" in capsys.readouterr().err
    assert listing(folder(job, "import")) == []


def test_sweep_stale_only_removes_names_nightlab_creates(tmp_path: Path) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG"])
    mine = [
        job.output / ".nightlab.tmp-ab12cd_9",
        job.output / ".tmp-deliver-ab12cd_9",
        job.root / ".report-ab12cd_9",
        job.root / ".tmp-deliver-ab12cd_9",
        folder(job, "develop") / ".tmp-ab12cd_9",
        folder(job, "develop") / ".tmp-materialise-ab12cd_9",
        folder(job, "develop") / ".tmp-reject-0123456789ab",
    ]
    others = [
        job.output / ".tmp-deliver-precious",  # 8 chars would match; this has 8: see below
        job.output / ".tmp-deliver-notes.txt",
        job.output / ".tmp-my-backup",
        job.output / ".nightlab.tmp-",
        job.output / ".nightlab.tmp-UPPER123",
        job.root / ".report-final.json",
        job.root / ".tmp-keep",
        folder(job, "develop") / ".tmp-1",
        folder(job, "develop") / ".tmp-reject-xyz",
        folder(job, "develop") / ".tmp-ab12cd_9-extra",
    ]
    for path in mine + others:
        path.write_bytes(b"x")
    sweep_stale(job)
    assert not any(p.exists() for p in mine)
    survivors = [p for p in others if p.exists()]
    # the one name that is indistinguishable from a real temp name is allowed to go
    assert set(others) - set(survivors) <= {job.output / ".tmp-deliver-precious"}


def test_sweep_stale_removes_temporary_input_records(tmp_path: Path) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG"])
    stale = job.root / ".input-ab12cd_9"
    stale.write_text("{")
    mine = job.root / ".input-mine"
    mine.write_text("x")
    sweep_stale(job)
    assert not stale.exists() and mine.exists()

"""Job maintenance: locking, stale temp sweep, folder repair, clean with a broken config."""

import logging
import os
import sys
from pathlib import Path

import pytest

from nightlab.cli import main
from nightlab.job import JobError, job_lock, open_job, sweep_stale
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
        job.root / ".tmp-deliver-abc",
        job.root / ".report-xyz",
        folder(job, "develop") / ".tmp-123",
        folder(job, "local") / ".tmp-materialise-9",
        job.output / ".nightlab.tmp-q1",
        job.output / ".tmp-deliver-zz",
    ]
    for path in stale:
        path.mkdir() if path.name in (".tmp-123", ".nightlab.tmp-q1", ".tmp-deliver-abc") else (
            path.write_bytes(b"junk")
        )
    (folder(job, "develop") / ".tmp-123" / "inner.txt").write_text("i")
    os.symlink(outside, folder(job, "crop") / ".tmp-link")
    keep = [
        folder(job, "develop") / ".hidden.jpg",
        job.output / ".other",
        job.output / "keep.jpg",
        job.root / "run.log",
    ]
    for path in keep:
        path.write_bytes(b"k")
    sweep_stale(job)
    for path in stale:
        assert not path.exists(), path
    assert not (folder(job, "crop") / ".tmp-link").is_symlink()
    assert (outside / "precious.txt").read_text() == "x"
    for path in keep:
        assert path.exists(), path
    assert (folder(job, "import") / "A.JPG").is_symlink()


def test_run_sweeps_stale_temp(tmp_path: Path) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG"])
    (folder(job, "develop") / ".tmp-old").mkdir()
    assert main(["run", "--output", str(job.output)]) == 0
    assert not (folder(job, "develop") / ".tmp-old").exists()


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

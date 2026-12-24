"""`run.log` is rotated daily and about 30 days are kept, across separate runs."""

import logging
import os
import time
from pathlib import Path

import pytest

from nightlab import cli
from nightlab.job import Job
from nightlab.tools.base import umask_mode

DAY = 24 * 60 * 60


def write_log_line(job: Job, text: str) -> None:
    """What one `nightlab run` does with the log: attach, log, tear down (a fresh handler)."""
    handlers: list[logging.Handler] = []
    cli._attach_log_file(job, handlers, False)
    try:
        logging.getLogger("nightlab").setLevel(logging.INFO)
        logging.getLogger("nightlab.test").info(text)
    finally:
        cli._teardown_logging(handlers)


def make_job(tmp_path: Path) -> Job:
    (tmp_path / ".nightlab").mkdir()
    return Job(tmp_path)


def backups(job: Job) -> list[Path]:
    return sorted(job.root.glob("run.log.*"))


def age_file(path: Path, days: float) -> None:
    then = time.time() - days * DAY
    os.utime(path, (then, then))


def test_a_log_from_an_earlier_day_is_set_aside_by_the_next_run(tmp_path: Path) -> None:
    job = make_job(tmp_path)
    job.log_path.write_text("old entry\n")
    age_file(job.log_path, 2)
    write_log_line(job, "new entry")
    assert "new entry" in job.log_path.read_text()
    assert "old entry" not in job.log_path.read_text()
    [backup] = backups(job)
    assert backup.read_text() == "old entry\n"


def test_a_log_of_the_same_day_is_appended_to(tmp_path: Path) -> None:
    job = make_job(tmp_path)
    write_log_line(job, "first run")
    write_log_line(job, "second run")
    text = job.log_path.read_text()
    assert "first run" in text and "second run" in text
    assert backups(job) == []


def test_only_thirty_daily_backups_are_kept(tmp_path: Path) -> None:
    job = make_job(tmp_path)
    for index in range(1, 36):  # 2026-11-01 ... 2026-12-05, oldest first
        day = f"2026-{11 + (index - 1) // 30:02d}-{(index - 1) % 30 + 1:02d}"
        (job.root / f"run.log.{day}").write_text(day)
    job.log_path.write_text("yesterday\n")
    age_file(job.log_path, 2)
    write_log_line(job, "today")
    kept = backups(job)
    assert len(kept) == 30
    names = [path.name for path in kept]
    assert "run.log.2026-11-01" not in names and "run.log.2026-11-06" not in names
    assert "run.log.2026-11-07" in names and "run.log.2026-12-05" in names


def test_a_fresh_and_a_rotated_log_use_the_umask_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(tmp_path)
    old_mask = os.umask(0o027)
    try:
        job.log_path.write_text("old\n")
        os.chmod(job.log_path, umask_mode())
        age_file(job.log_path, 2)
        write_log_line(job, "new")
    finally:
        os.umask(old_mask)
    assert job.log_path.stat().st_mode & 0o777 == 0o640
    [backup] = backups(job)
    assert backup.stat().st_mode & 0o777 == 0o640

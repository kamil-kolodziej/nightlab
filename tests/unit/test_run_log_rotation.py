"""`run.log` is rotated daily and about 30 days are kept, across separate runs."""

import logging
import os
import time
from datetime import date, datetime, timedelta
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


def test_a_log_of_the_same_day_is_appended_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    noon = datetime.now().replace(hour=12, minute=0, second=0, microsecond=0).timestamp()
    monkeypatch.setattr(time, "time", lambda: noon)  # the test cannot straddle midnight
    job = make_job(tmp_path)
    job.log_path.write_text("earlier run\n")
    os.utime(job.log_path, (noon - 3600, noon - 3600))
    write_log_line(job, "second run")
    text = job.log_path.read_text()
    assert "earlier run" in text and "second run" in text
    assert backups(job) == []


def dated_backup(job: Job, days_ago: int) -> Path:
    path = job.root / f"run.log.{date.today() - timedelta(days=days_ago):%Y-%m-%d}"
    path.write_text(f"{days_ago} days ago")
    return path


def test_rotated_logs_older_than_thirty_days_are_deleted(tmp_path: Path) -> None:
    job = make_job(tmp_path)
    too_old = [dated_backup(job, 31), dated_backup(job, 400)]
    recent = [dated_backup(job, 29), dated_backup(job, 30), dated_backup(job, 1)]
    other = [job.root / "run.log.bak", job.root / "run.log.2026-13-45", job.root / "run.logs"]
    for path in other:
        path.write_text("not a rotated log")
    job.log_path.write_text("current\n")
    write_log_line(job, "today")
    for path in too_old:
        assert not path.exists(), path
    for path in [*recent, *other]:
        assert path.exists(), path
    assert "current" in job.log_path.read_text()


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

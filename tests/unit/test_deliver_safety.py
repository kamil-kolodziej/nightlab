"""Delivery safety: atomic publishing, no overwrite, file modes, tool output contract."""

import os
from pathlib import Path
from typing import Any

import pytest

from nightlab import fileops
from tests.unit.test_engine import do_run, folder, listing, make_job


def test_deliver_midway_failure_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG", "B.JPG"])

    def broken_copy(src: Any, dst: Any, *a: Any, **k: Any) -> None:
        dst.write(b"trunc")
        raise OSError("disk full")

    monkeypatch.setattr(fileops.shutil, "copyfileobj", broken_copy)
    report = do_run(job, cfg)
    monkeypatch.undo()
    assert report.error_count == 2
    assert sorted(p.name for p in job.output.iterdir()) == [".nightlab"]
    # photos are not 'done': a re-run delivers them
    again = do_run(job, cfg)
    assert again.ok
    assert sorted(p.name for p in job.output.iterdir() if p.name != ".nightlab") == [
        "A.JPG",
        "B.JPG",
    ]


def test_deliver_fallback_without_hardlinks_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src.bin"
    src.write_bytes(b"new")
    out = tmp_path / "out"
    out.mkdir()

    def no_link(*a: object, **k: object) -> None:
        raise PermissionError("no hard links")

    monkeypatch.setattr(os, "link", no_link)
    assert fileops.link_no_overwrite(src, out / "t.bin")
    assert (out / "t.bin").read_bytes() == b"new"
    assert not fileops.link_no_overwrite(src, out / "t.bin")
    assert [p.name for p in out.iterdir()] == ["t.bin"]


def test_tool_returning_foreign_path_is_error_and_input_survives(tmp_path: Path) -> None:
    job, inp, cfg = make_job(tmp_path, ["A.JPG", "B.JPG"], local="escaper")
    report = do_run(job, cfg)
    assert report.error_count == 2
    assert "out_dir" in report.problems[0].message
    assert (inp / "A.JPG").read_bytes() == b"content-of-A.JPG"
    assert (folder(job, "develop") / "A.JPG").is_symlink()
    assert listing(job.output) == [".nightlab"]


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def test_delivered_file_and_report_honour_umask(tmp_path: Path) -> None:
    old = os.umask(0o027)
    try:
        job, _, cfg = make_job(tmp_path, ["A.JPG"])
        do_run(job, cfg)
        expected = 0o666 & ~0o027
        assert (job.output / "A.JPG").stat().st_mode & 0o777 == expected
        assert job.report_path.stat().st_mode & 0o777 == expected
    finally:
        os.umask(old)

import os
from pathlib import Path

import pytest

from nightlab.config import load_config
from nightlab.engine import run
from nightlab.job import (
    CleanAborted,
    Job,
    JobError,
    clean_job,
    needs_confirmation,
)
from nightlab.steps import STEP_FOLDERS
from tests.fakes import make_registry
from tests.unit.test_engine import do_run, make_job


def step_contents(job: Job) -> list[str]:
    return sorted(
        str(p.relative_to(job.root))
        for folder in STEP_FOLDERS.values()
        for p in (job.root / folder).rglob("*")
    )


def test_clean_removes_step_contents_keeps_rest(tmp_path: Path) -> None:
    job, inp, cfg = make_job(tmp_path, ["A.JPG", "B.ARW"], develop="fake_develop")
    do_run(job, cfg)
    (job.root / "run.log").write_text("log")
    assert step_contents(job)
    removed = clean_job(job, reasons=[], assume_yes=False, confirm=None)
    assert removed > 0
    assert step_contents(job) == []
    for folder in STEP_FOLDERS.values():
        assert (job.root / folder).is_dir()
    assert (job.root / "pipeline.toml").is_file()
    assert (job.root / "report.json").is_file()
    assert (job.root / "run.log").read_text() == "log"
    assert sorted(p.name for p in job.output.iterdir() if p.name != ".nightlab") == [
        "A.JPG",
        "B.tif",
    ]
    assert (inp / "A.JPG").read_bytes() == b"content-of-A.JPG"


def test_clean_unlinks_symlink_not_target(tmp_path: Path) -> None:
    job, inp, _ = make_job(tmp_path, ["A.JPG"])
    link = job.step_dir("import") / "A.JPG"
    assert link.is_symlink()
    clean_job(job, reasons=[], assume_yes=True, confirm=None)
    assert not link.exists() and not link.is_symlink()
    assert (inp / "A.JPG").read_bytes() == b"content-of-A.JPG"


def test_clean_symlinked_directory_is_unlinked_only(tmp_path: Path) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG"])
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    (outside / "sub").mkdir()
    (outside / "sub" / "deep.txt").write_text("deep")
    os.symlink(outside, job.step_dir("crop") / "dirlink")
    # a real dir that contains a symlink to the outside dir
    real = job.step_dir("style") / "realdir"
    real.mkdir()
    os.symlink(outside, real / "inner")
    clean_job(job, reasons=[], assume_yes=True, confirm=None)
    assert (outside / "keep.txt").read_text() == "keep"
    assert (outside / "sub" / "deep.txt").read_text() == "deep"
    assert step_contents(job) == []


def test_clean_refuses_step_folder_symlinked_elsewhere(tmp_path: Path) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG"])
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious.txt").write_text("x")
    folder = job.step_dir("crop")
    folder.rmdir()
    os.symlink(outside, folder)
    with pytest.raises(JobError):
        clean_job(job, reasons=[], assume_yes=True, confirm=None)
    assert (outside / "precious.txt").read_text() == "x"


def test_needs_confirmation_reasons(tmp_path: Path) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG", "B.JPG"], cull="manual")
    config = load_config(job.config_path)
    reasons = needs_confirmation(job, config, make_registry())
    assert any("waiting" in r for r in reasons)
    assert not any("regular" in r for r in reasons)

    job2, _, _ = make_job(tmp_path / "second", ["A.JPG"], import_tool="copy")
    reasons2 = needs_confirmation(job2, load_config(job2.config_path), make_registry())
    assert any("regular" in r for r in reasons2)

    job3, _, _ = make_job(tmp_path / "third", ["A.JPG"])
    assert needs_confirmation(job3, load_config(job3.config_path), make_registry()) == []


def test_non_interactive_with_reasons_aborts_and_deletes_nothing(tmp_path: Path) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG"], cull="manual")
    before = step_contents(job)
    with pytest.raises(CleanAborted):
        clean_job(job, reasons=["something"], assume_yes=False, confirm=None)
    assert step_contents(job) == before


def test_interactive_confirmation(tmp_path: Path) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG"])
    with pytest.raises(CleanAborted):
        clean_job(job, reasons=["r"], assume_yes=False, confirm=lambda reasons: False)
    assert step_contents(job)
    clean_job(job, reasons=["r"], assume_yes=False, confirm=lambda reasons: True)
    assert step_contents(job) == []


def test_run_after_clean_does_nothing(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG", "B.JPG"], cull="manual")
    clean_job(job, reasons=["x"], assume_yes=True, confirm=None)
    report = run(job, load_config(cfg), make_registry())
    assert all(not s.new for s in report.steps if s.new is not None)
    assert all(not s.waiting for s in report.steps if s.waiting is not None)
    assert [p.name for p in job.output.iterdir()] == [".nightlab"]

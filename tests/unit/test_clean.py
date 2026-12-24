import os
from pathlib import Path

import pytest

from nightlab.clean import CleanAborted, clean_job, needs_confirmation
from nightlab.config import load_config
from nightlab.engine import run
from nightlab.job import Job, JobError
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
    (job.root / "run.log.2026-12-25").write_text("older log")
    assert step_contents(job)
    removed = clean_job(job, reasons=[], assume_yes=False, confirm=None)
    assert removed > 0
    assert step_contents(job) == []
    for folder in STEP_FOLDERS.values():
        assert (job.root / folder).is_dir()
    assert (job.root / "pipeline.toml").is_file()
    assert (job.root / "report.json").is_file()
    assert (job.root / "run.log").read_text() == "log"
    assert (job.root / "run.log.2026-12-25").read_text() == "older log"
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


def real_edit(job: Job, step: str, name: str, content: bytes = b"my edit") -> Path:
    path = job.step_dir(step) / name
    path.write_bytes(content)
    return path


def test_needs_confirmation_reports_real_files_of_undelivered_photos(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG", "B.JPG"], local="manual")
    do_run(job, cfg)  # both wait at `local`; the materialised copies in 03_develop are real
    reasons = needs_confirmation(job, load_config(job.config_path), make_registry())
    text = " ".join(reasons)
    assert "2 real file(s)" in text and "03_develop" in text and "only copy" in text


def test_needs_confirmation_looks_at_rejected_folders_too(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["P1.JPG", "P2.JPG"], cull="reject_odd")
    do_run(job, cfg)
    assert needs_confirmation(job, load_config(job.config_path), make_registry()) == []
    (job.step_dir("cull") / "_rejected" / "P1.JPG").unlink()
    real_edit(job, "cull", "P1.JPG")  # a real file moved back into _rejected/ by the user
    os.rename(job.step_dir("cull") / "P1.JPG", job.step_dir("cull") / "_rejected" / "P1.JPG")
    reasons = needs_confirmation(job, load_config(job.config_path), make_registry())
    assert any("1 real file(s)" in r and "_rejected" in r and "02_cull" in r for r in reasons)


def test_needs_confirmation_ignores_delivered_symlinks_dotfiles_and_readmes(
    tmp_path: Path,
) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG", "B.JPG"], develop="fake_develop")
    do_run(job, cfg)  # everything delivered
    real_edit(job, "develop", "A.JPG")  # real, but A is delivered
    real_edit(job, "local", ".hidden.jpg")
    real_edit(job, "local", "_NIGHTLAB_README.txt")
    os.symlink(tmp_path / "in" / "B.JPG", job.step_dir("style") / "Z.JPG")  # a link, not a copy
    assert needs_confirmation(job, load_config(job.config_path), make_registry()) == []
    real_edit(job, "retouch", "Z.JPG")  # an undelivered stem with a real file
    assert needs_confirmation(job, load_config(job.config_path), make_registry())


def test_needs_confirmation_counts_a_letter_case_variant_in_the_output_as_delivered(
    tmp_path: Path,
) -> None:
    job, _, cfg = make_job(tmp_path, ["IMG_1.JPG"], develop="fake_develop")
    do_run(job, cfg)
    (job.output / "IMG_1.JPG").rename(job.output / "img_1.jpg")  # delivered, spelled differently
    (job.step_dir("retouch") / "IMG_1.JPG").unlink(missing_ok=True)
    real_edit(job, "retouch", "IMG_1.JPG")  # a real file, not a link into the originals
    assert (job.step_dir("retouch") / "IMG_1.JPG").is_file()
    assert needs_confirmation(job, load_config(job.config_path), make_registry()) == []


def test_clean_aborts_without_yes_when_a_real_file_would_be_lost(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from nightlab.cli import main

    job, _, cfg = make_job(tmp_path, ["A.JPG"], local="manual")
    do_run(job, cfg)
    before = step_contents(job)
    assert main(["clean", "--output", str(job.output)]) == 1
    assert "confirmation required" in capsys.readouterr().err
    assert step_contents(job) == before
    assert main(["clean", "--output", str(job.output), "--yes"]) == 0
    assert step_contents(job) == []

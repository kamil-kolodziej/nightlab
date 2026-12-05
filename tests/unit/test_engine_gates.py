"""Engine edge cases: manual gates, materialisation, ambiguous and broken files, reporting."""

import json
import logging
import os
from pathlib import Path

import pytest

from nightlab.steps import README_NAME
from tests.helpers import hidden_files
from tests.unit.test_engine import do_run, folder, listing, make_job


def test_readme_write_failure_does_not_abort_run(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG", "B.JPG"], cull="manual", local="manual")
    (folder(job, "cull") / README_NAME).mkdir()
    report = do_run(job, cfg)
    assert any(p.step == "cull" for p in report.problems)
    assert report.stats("local").waiting == 0  # nothing reached local, but the run completed
    assert job.report_path.exists()


@pytest.mark.parametrize(("gate", "prev"), [("export", "crop"), ("develop", "cull")])
def test_every_noncull_gate_materialises(tmp_path: Path, gate: str, prev: str) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG"], **{gate: "manual"})
    report = do_run(job, cfg)
    assert report.stats(gate).waiting == 1
    prev_file = folder(job, prev) / "A.JPG"
    assert prev_file.is_file() and not prev_file.is_symlink()
    assert prev_file.read_bytes() == b"content-of-A.JPG"
    assert (folder(job, gate) / README_NAME).is_file()


def test_develop_gate_after_manual_cull_does_not_copy_import(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.ARW", "A.JPG"], cull="manual", develop="manual")
    do_run(job, cfg)
    os.symlink((folder(job, "import") / "A.JPG").resolve(), folder(job, "cull") / "A.JPG")
    do_run(job, cfg)
    assert (folder(job, "import") / "A.ARW").is_symlink()
    assert (folder(job, "import") / "A.JPG").is_symlink()


def test_ambiguous_waiting_candidate_is_reported(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG", "B.JPG"], cull="manual")
    (folder(job, "import") / "A.jpeg").write_bytes(b"dup")
    report = do_run(job, cfg)
    assert [p.photo for p in report.problems] == ["A"]
    assert "ambiguous" in report.problems[0].message
    assert report.stats("cull").waiting == 1


def test_broken_twin_does_not_break_good_raw(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.ARW", "A.JPG"])
    link = folder(job, "import") / "A.JPG"
    link.unlink()
    os.symlink(tmp_path / "gone.jpg", link)
    report = do_run(job, cfg)
    assert report.ok
    assert listing(job.output) == [".nightlab", "A.ARW"]


def test_engine_interrupt_writes_partial_report(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG"], local="interrupter")
    old = job.report_path
    old.write_text(json.dumps({"stale": True}))
    with pytest.raises(KeyboardInterrupt):
        do_run(job, cfg)
    data = json.loads(old.read_text())
    assert data["last_run"]["interrupted"] is True
    assert "stale" not in data
    assert hidden_files(job.root) == []


def test_normal_report_not_interrupted(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG"])
    do_run(job, cfg)
    assert json.loads(job.report_path.read_text())["last_run"]["interrupted"] is False


def test_report_warnings_populated(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG"], develop="fake_develop")
    report = do_run(job, cfg)
    assert any("fake_develop" in w for w in report.warnings)
    data = json.loads(job.report_path.read_text())
    assert any("fake_develop" in w for w in data["last_run"]["warnings"])
    # handler is removed again
    assert not [h for h in logging.getLogger("nightlab").handlers if "Collector" in repr(h)]

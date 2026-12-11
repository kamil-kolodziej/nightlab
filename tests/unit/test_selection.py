"""The decisions of the owner: the file with them and what the engine does with them."""

import json
from pathlib import Path

import pytest

from nightlab.config import load_config
from nightlab.engine import run
from nightlab.job import create_job
from nightlab.rejection import publish_rejected
from nightlab.selection import KEEP, REJECT, Selection
from tests.conftest import make_source_jpeg
from tests.fakes import make_registry
from tests.helpers import write_config


def make_job(tmp_path: Path, names: tuple[str, ...] = ("A1.JPG", "A2.JPG")) -> tuple[Path, Path]:
    """A job with two photos and a judge that rejects every second one."""
    source = tmp_path / "in"
    source.mkdir(parents=True, exist_ok=True)
    for number, name in enumerate(names):
        make_source_jpeg(source / name, size=(64, 48), taken=f"2026:01:02 03:{number:02d}:05")
    config_path = write_config(tmp_path / "cfg.toml", cull="reject_odd")
    config = load_config(config_path)
    registry = make_registry()
    job = create_job(tmp_path / "out", source, config_path, config, registry)
    return job, config_path


# ------------------------------------------------------------------ the file
def test_the_decisions_are_written_and_read(tmp_path: Path) -> None:
    path = tmp_path / "selection.json"
    selection = Selection(path)
    selection.set("A1", KEEP)
    selection.set("A2", REJECT)
    selection.save()
    again = Selection.load(path)
    assert again.get("A1") == KEEP
    assert again.get("A2") == REJECT
    assert again.get("A3") == ""


def test_a_decision_can_be_undone(tmp_path: Path) -> None:
    selection = Selection(tmp_path / "selection.json")
    selection.set("A1", REJECT)
    selection.set("A1", "")
    assert selection.get("A1") == ""


def test_an_unknown_choice_is_refused(tmp_path: Path) -> None:
    selection = Selection(tmp_path / "selection.json")
    with pytest.raises(ValueError):
        selection.set("A1", "maybe")


def test_a_damaged_file_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "selection.json"
    path.write_text("{not json", encoding="utf-8")
    assert Selection.load(path).decisions == {}


def test_a_file_with_another_shape_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "selection.json"
    path.write_text(json.dumps({"photos": {"A1": "keep", "A2": "maybe"}}), encoding="utf-8")
    selection = Selection.load(path)
    assert selection.get("A1") == KEEP
    assert selection.get("A2") == ""


def test_a_missing_file_is_no_decision(tmp_path: Path) -> None:
    assert Selection.load(tmp_path / "selection.json").decisions == {}


# ------------------------------------------------------------------ the engine
def test_a_photo_the_owner_keeps_is_not_rejected(tmp_path: Path) -> None:
    job, config_path = make_job(tmp_path)
    selection = Selection(job.root / "selection.json")
    selection.set("A1", KEEP)  # the judge would reject it
    selection.save()
    report = run(job, load_config(config_path), make_registry())
    assert "A1" not in report.rejected
    assert (job.output / "A1.JPG").is_file()


def test_a_photo_the_owner_rejects_is_rejected(tmp_path: Path) -> None:
    job, config_path = make_job(tmp_path)
    selection = Selection(job.root / "selection.json")
    selection.set("A2", REJECT)  # the judge would keep it
    selection.save()
    report = run(job, load_config(config_path), make_registry())
    assert "A2" in report.rejected
    assert report.rejected["A2"].tool == "owner"
    assert not (job.output / "A2.JPG").exists()


def test_without_a_decision_the_judge_decides(tmp_path: Path) -> None:
    job, config_path = make_job(tmp_path)
    report = run(job, load_config(config_path), make_registry())
    assert "A1" in report.rejected
    assert report.rejected["A1"].tool == "reject_odd"


def test_the_owner_can_keep_a_photo_that_is_rejected_twice(tmp_path: Path) -> None:
    job, config_path = make_job(tmp_path)
    run(job, load_config(config_path), make_registry())  # A1 is rejected by the judge
    # the photo is rejected once more, in a later step
    publish_rejected(job.step_dir("local"), "A1", [job.step_dir("import") / "A1.JPG"])
    selection = Selection(job.root / "selection.json")
    selection.set("A1", KEEP)
    selection.save()
    report = run(job, load_config(config_path), make_registry())
    assert "A1" not in report.rejected
    assert (job.output / "A1.JPG").is_file()


def test_the_owner_can_reject_a_photo_that_is_almost_delivered(tmp_path: Path) -> None:
    job, config_path = make_job(tmp_path)
    run(job, load_config(config_path), make_registry())  # A2 was delivered
    # A2 is not delivered any more: it waits in the step before the export
    (job.output / "A2.JPG").unlink()
    (job.step_dir("export") / "A2.JPG").unlink()
    selection = Selection(job.root / "selection.json")
    selection.set("A2", REJECT)
    selection.save()
    report = run(job, load_config(config_path), make_registry())
    assert "A2" in report.rejected
    assert report.rejected["A2"].tool == "owner"
    assert not (job.output / "A2.JPG").exists()

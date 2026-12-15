import json
import logging
import os
from pathlib import Path

import pytest

from nightlab.config import default_config_path, load_config
from nightlab.job import Job, JobError, create_job, job_exists, open_job
from nightlab.registry import Registry
from nightlab.steps import STEP_FOLDERS
from tests.fakes import make_registry
from tests.helpers import make_input, write_config


def real_registry() -> Registry:
    return make_registry()


def _create(out: Path, input_dir: Path | None, import_tool: str = "link") -> Job:
    cfg_path = write_config(out.parent / "cfg.toml", import_tool=import_tool)
    return create_job(out, input_dir, cfg_path, load_config(cfg_path), real_registry())


def test_create_job_layout_and_snapshot(tmp_path: Path) -> None:
    inp = make_input(tmp_path / "in", ["A.ARW"])
    out = tmp_path / "out"
    cfg_path = write_config(tmp_path / "cfg.toml")
    job = create_job(out, inp, cfg_path, load_config(cfg_path), real_registry())
    assert job_exists(out)
    for folder in STEP_FOLDERS.values():
        assert (out / ".nightlab" / folder).is_dir()
    assert (out / ".nightlab" / "pipeline.toml").read_bytes() == cfg_path.read_bytes()
    assert job.output == out
    assert not [p for p in out.iterdir() if p.name.startswith(".nightlab.tmp")]


def test_default_config_snapshot(tmp_path: Path) -> None:
    inp = make_input(tmp_path / "in", ["A.JPG"])
    out = tmp_path / "out"
    create_job(
        out,
        inp,
        default_config_path(),
        load_config(default_config_path()),
        real_registry(),
    )
    assert (out / ".nightlab" / "pipeline.toml").read_bytes() == default_config_path().read_bytes()


def test_link_import(tmp_path: Path) -> None:
    inp = make_input(tmp_path / "in", ["A.ARW", "A.JPG", "B.jpg", "notes.txt", ".hid.jpg"])
    (inp / "sub").mkdir()
    (inp / "sub" / "C.jpg").write_bytes(b"c")
    before = {p.name: p.read_bytes() for p in inp.iterdir() if p.is_file()}
    out = tmp_path / "out"
    _create(out, inp, "link")
    imp = out / ".nightlab" / "01_import"
    names = sorted(p.name for p in imp.iterdir())
    assert names == ["A.ARW", "A.JPG", "B.jpg"]
    for p in imp.iterdir():
        assert p.is_symlink()
        target = os.readlink(p)
        assert os.path.isabs(target)
        assert Path(target) == (inp / p.name).resolve()
    assert before == {p.name: p.read_bytes() for p in inp.iterdir() if p.is_file()}


def test_copy_import_preserves_mtime(tmp_path: Path) -> None:
    inp = make_input(tmp_path / "in", ["A.ARW", "B.jpg"])
    os.utime(inp / "A.ARW", (1_000_000_000, 1_000_000_000))
    out = tmp_path / "out"
    _create(out, inp, "copy")
    imp = out / ".nightlab" / "01_import"
    a = imp / "A.ARW"
    assert a.is_file() and not a.is_symlink()
    assert a.read_bytes() == (inp / "A.ARW").read_bytes()
    assert int(a.stat().st_mtime) == 1_000_000_000


def test_manual_import_needs_no_input(tmp_path: Path) -> None:
    out = tmp_path / "out"
    _create(out, None, "manual")
    assert list((out / ".nightlab" / "01_import").iterdir()) == []


def test_duplicate_kind_in_input_fails_cleanly(tmp_path: Path) -> None:
    inp = make_input(tmp_path / "in", ["A.ARW", "A.DNG"])
    out = tmp_path / "out"
    with pytest.raises(JobError, match="A"):
        _create(out, inp, "link")
    assert not (out / ".nightlab").exists()
    assert not out.exists() or list(out.iterdir()) == []


def test_missing_input_errors(tmp_path: Path) -> None:
    out = tmp_path / "out"
    with pytest.raises(JobError, match="--input"):
        _create(out, None, "link")
    with pytest.raises(JobError, match="does not exist"):
        _create(out, tmp_path / "nope", "copy")
    assert not (out / ".nightlab").exists()


def test_create_refuses_existing_job(tmp_path: Path) -> None:
    inp = make_input(tmp_path / "in", ["A.ARW"])
    out = tmp_path / "out"
    _create(out, inp)
    with pytest.raises(JobError, match="already exists"):
        _create(out, inp)


def test_open_job_warns_when_input_given(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    inp = make_input(tmp_path / "in", ["A.ARW"])
    out = tmp_path / "out"
    _create(out, inp)
    with caplog.at_level(logging.WARNING):
        job = open_job(out, input_dir=tmp_path / "does-not-matter")
    assert job.output == out
    assert "--input" in caplog.text
    with pytest.raises(JobError):
        open_job(tmp_path / "nojob")


def test_create_job_records_the_input_folder_and_its_files(tmp_path: Path) -> None:
    inp = make_input(tmp_path / "in", ["B.jpg", "A.ARW", "A.JPG", "notes.txt", ".hid.jpg"])
    (inp / "sub").mkdir()
    out = tmp_path / "out"
    _create(out, inp)
    data = json.loads((out / ".nightlab" / "input.json").read_text())
    assert data == {"format": 1, "input": str(inp), "files": ["A.ARW", "A.JPG", "B.jpg"]}
    manual = tmp_path / "manual"
    manual.mkdir()
    _create(manual / "out", None, "manual")
    data = json.loads((manual / "out" / ".nightlab" / "input.json").read_text())
    assert data == {"format": 1, "input": None, "files": []}

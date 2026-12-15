"""A source that is deleted while a tool runs is reported as such, not as a modification."""

import os
from pathlib import Path
from typing import Any

import pytest

from nightlab.config import load_config, validate
from nightlab.engine import run
from nightlab.job import Job, create_job
from nightlab.tools.base import JudgeInput, ToolContext, Verdict
from tests.fakes import EDIT_STEPS, _Base, make_registry
from tests.helpers import make_input, write_config


class SourceDeleter(_Base):
    """A tool that runs while the user deletes the original (here: the tool does it)."""

    name = "source_deleter"
    steps = EDIT_STEPS | {"develop", "export"}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        input_path.resolve().unlink()
        out = self._out(input_path, out_dir)
        out.write_bytes(b"output")
        return out


class InputDeleter(_Base):
    """Deletes its own input file (the previous step's result)."""

    name = "input_deleter"
    steps = EDIT_STEPS | {"develop", "export"}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        input_path.unlink()
        out = self._out(input_path, out_dir)
        out.write_bytes(b"output")
        return out


class DeletingJudge:
    name = "deleting_judge"
    steps = frozenset({"cull"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = False

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return []

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        photo.working_file.resolve().unlink()
        return Verdict(keep=True)


class DeletingGroupJudge(DeletingJudge):
    name = "deleting_group"
    group = True

    def judge_group(self, photos: Any, ctx: ToolContext) -> Any:
        photos[0].working_file.resolve().unlink()
        return {p.stem: Verdict(keep=True) for p in photos}


class Modifier(_Base):
    name = "modifier"
    steps = EDIT_STEPS | {"develop", "export"}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        with input_path.open("ab") as handle:
            handle.write(b"more")
        out = self._out(input_path, out_dir)
        out.write_bytes(b"output")
        return out


def run_with(tmp_path: Path, tool: type, **steps: str) -> tuple[Job, Any]:
    inp = make_input(tmp_path / "in", ["A.JPG"])
    cfg = write_config(tmp_path / "cfg.toml", "", **steps)
    registry = make_registry(tool)
    config = load_config(cfg)
    validate(config, registry)
    job = create_job(tmp_path / "out", inp, cfg, config, registry)
    return job, run(job, load_config(cfg), registry)


def messages(report: Any) -> list[str]:
    return [p.message for p in report.problems]


def test_a_deleted_source_is_reported_as_disappeared(tmp_path: Path) -> None:
    _, report = run_with(tmp_path, SourceDeleter, local="source_deleter")
    assert report.error_count == 1
    assert "source file disappeared during processing" in messages(report)[0]
    assert "modified" not in messages(report)[0]
    assert report.problems[0].photo == "A"


def test_a_deleted_input_is_reported_as_disappeared(tmp_path: Path) -> None:
    _, report = run_with(tmp_path, InputDeleter, local="fake_a", style="input_deleter")
    assert "source file disappeared during processing" in messages(report)[0]


def test_a_judge_that_loses_the_source_reports_it_too(tmp_path: Path) -> None:
    _, report = run_with(tmp_path, DeletingJudge, cull="deleting_judge")
    assert "source file disappeared during processing" in messages(report)[0]


def test_a_group_judge_that_loses_the_source_reports_it_too(tmp_path: Path) -> None:
    _, report = run_with(tmp_path, DeletingGroupJudge, cull="deleting_group")
    assert "source file disappeared during processing" in messages(report)[0]


def test_a_changed_file_is_still_a_modification(tmp_path: Path) -> None:
    _, report = run_with(tmp_path, Modifier, local="modifier")
    assert "modified its input" in messages(report)[0]
    assert "disappeared" not in messages(report)[0]


def test_the_message_names_the_file_without_its_directory(tmp_path: Path) -> None:
    _, report = run_with(tmp_path, SourceDeleter, local="source_deleter")
    assert "A.JPG" in messages(report)[0]
    assert str(tmp_path) not in messages(report)[0]


def test_a_deleted_link_input_is_reported_as_disappeared(tmp_path: Path) -> None:
    # retouch gets the `none` link of 05_style, which points to the real file in 04_local
    _, report = run_with(
        tmp_path, InputDeleter, local="fake_a", style="none", retouch="input_deleter"
    )
    assert report.error_count == 1
    assert "source file disappeared during processing" in messages(report)[0]
    assert str(tmp_path) not in messages(report)[0]


class SameSizeRewriter(_Base):
    """Rewrites its input in place with bytes of the same length and restores its times."""

    name = "same_size_rewriter"
    steps = EDIT_STEPS | {"develop", "export"}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        info = input_path.stat()
        input_path.write_bytes(bytes(reversed(input_path.read_bytes())))
        os.utime(input_path, ns=(info.st_atime_ns, info.st_mtime_ns))
        out = self._out(input_path, out_dir)
        out.write_bytes(b"output")
        return out


class SameSizeReplacer(_Base):
    """Replaces its input by another file of the same size that carries the old times."""

    name = "same_size_replacer"
    steps = EDIT_STEPS | {"develop", "export"}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        real = input_path.resolve()
        info = real.stat()
        new = real.with_name(".new-" + real.name)
        new.write_bytes(bytes(reversed(real.read_bytes())))
        os.utime(new, ns=(info.st_atime_ns, info.st_mtime_ns))
        os.replace(new, real)
        out = self._out(input_path, out_dir)
        out.write_bytes(b"output")
        return out


@pytest.mark.parametrize("tool", [SameSizeRewriter, SameSizeReplacer])
def test_a_same_size_change_with_restored_times_is_a_modification(
    tmp_path: Path, tool: type
) -> None:
    _, report = run_with(tmp_path, tool, local=tool.name)
    assert report.error_count == 1
    assert "modified its input" in messages(report)[0]

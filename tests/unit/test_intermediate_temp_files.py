"""Inside a step, the output of a tool is deleted once the next tool has succeeded."""

from pathlib import Path
from typing import Any

from nightlab.config import load_config, validate
from nightlab.engine import run
from nightlab.job import create_job
from nightlab.tools.base import JudgeInput, ToolContext, Verdict
from tests.fakes import _Base, make_registry
from tests.helpers import make_input, write_config


class TmpWatcher:
    """A judge that looks at which temporary files exist while it judges."""

    name = "tmp_watcher"
    steps = frozenset({"local"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = False
    seen: list[list[str]] = []  # noqa: RUF012

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return []

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        tmp = photo.working_file.parent.parent
        TmpWatcher.seen.append(
            sorted(str(p.relative_to(tmp)) for p in tmp.rglob("*") if p.is_file())
        )
        return Verdict(keep=True)


class Skipper(_Base):
    """Returns its input unchanged by not accepting it (raw files are skipped by the engine)."""

    name = "skipper"
    steps = frozenset({"local"})
    accepts = frozenset({"tiff"})


def go(tmp_path: Path, steps: dict[str, str], names: list[str]) -> Any:
    inp = make_input(tmp_path / "in", names)
    cfg = write_config(tmp_path / "cfg.toml", "", **steps)
    registry = make_registry(TmpWatcher, Skipper)
    config = load_config(cfg)
    validate(config, registry)
    job = create_job(tmp_path / "out", inp, cfg, config, registry)
    return job, run(job, config, registry)


def test_the_previous_tools_output_is_deleted_once_the_next_one_succeeded(tmp_path: Path) -> None:
    TmpWatcher.seen.clear()
    job, report = go(tmp_path, {"local": '["fake_a", "fake_b", "tmp_watcher"]'}, ["A.JPG", "B.JPG"])
    assert report.ok
    assert len(TmpWatcher.seen) == 2
    for files in TmpWatcher.seen:
        assert files == ["t1/" + files[0].split("/")[1]]  # only the second tool's output
    assert (job.step_dir("local") / "A.JPG").read_bytes().endswith(b"+A+B")


def test_the_steps_input_is_never_deleted(tmp_path: Path) -> None:
    TmpWatcher.seen.clear()
    job, _ = go(
        tmp_path,
        {"cull": "fake_a", "local": '["fake_b", "tmp_watcher"]'},
        ["A.JPG"],
    )
    # the file of the step before (the input of `local`) is not a temporary file
    assert TmpWatcher.seen == [["t0/A.JPG"]]
    assert (job.step_dir("local") / "A.JPG").is_file()


def test_a_skipped_tool_does_not_delete_the_file_it_passed_on(tmp_path: Path) -> None:
    TmpWatcher.seen.clear()
    job, report = go(tmp_path, {"local": '["fake_a", "skipper", "tmp_watcher"]'}, ["A.JPG"])
    assert report.ok and len(TmpWatcher.seen[0]) == 1
    assert (job.step_dir("local") / "A.JPG").read_bytes().endswith(b"+A")


def test_a_failing_next_tool_keeps_nothing_behind(tmp_path: Path) -> None:
    inp = make_input(tmp_path / "in", ["A.JPG"])
    cfg = write_config(
        tmp_path / "cfg.toml",
        '[options.boom]\nfail_id = "A"\n',
        local='["fake_a", "boom", "tmp_watcher"]',
    )
    registry = make_registry(TmpWatcher)
    config = load_config(cfg)
    validate(config, registry)
    job = create_job(tmp_path / "out", inp, cfg, config, registry)
    report = run(job, config, registry)
    assert report.error_count == 1
    assert [p.name for p in job.step_dir("local").glob(".*")] == []


def test_trailing_tools_after_the_last_judge_are_also_cleaned_up(tmp_path: Path) -> None:
    seen: list[list[str]] = []

    class Peek(_Base):
        name = "peek"
        steps = frozenset({"local"})
        accepts = frozenset({"tiff", "jpeg"})

        def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
            tmp = input_path.parent.parent
            seen.append(sorted(str(p.relative_to(tmp)) for p in tmp.rglob("*") if p.is_file()))
            out = self._out(input_path, out_dir)
            out.write_bytes(input_path.read_bytes() + b"+P")
            return out

    inp = make_input(tmp_path / "in", ["A.JPG"])
    cfg = write_config(
        tmp_path / "cfg.toml", "", local='["tmp_watcher", "fake_a", "fake_b", "peek"]'
    )
    registry = make_registry(TmpWatcher, Peek)
    config = load_config(cfg)
    validate(config, registry)
    job = create_job(tmp_path / "out", inp, cfg, config, registry)
    assert run(job, config, registry).ok
    assert len(seen[0]) == 1 and seen[0][0].startswith("t")  # only fake_b's output remains
    assert (job.step_dir("local") / "A.JPG").read_bytes().endswith(b"+A+B+P")

"""Judges in the engine: rejection state, restore, mixed lists, groups, errors."""

import os
import shutil
from pathlib import Path

import pytest

from nightlab.clean import clean_job, sweep_stale
from nightlab.config import load_config, validate
from nightlab.engine import run
from nightlab.job import Job, create_job
from nightlab.tools.base import JudgeInput, ToolContext, Verdict
from tests.fakes import (
    EDIT_STEPS,
    GroupKeepFirst,
    Recorder,
    RejectOdd,
    ScoreSpy,
    _Base,
    _Judge,
    make_registry,
)
from tests.helpers import make_input, write_config
from tests.unit.test_engine import delivered, do_run, folder, listing, make_job

REJ = "_rejected"


def rejected_dir(job: Job, step: str = "cull") -> Path:
    return folder(job, step) / REJ


def rejected(job: Job, step: str = "cull") -> list[str]:
    path = rejected_dir(job, step)
    return [n for n in listing(path) if not n.startswith(".")] if path.is_dir() else []


def make_four(tmp_path: Path, extra: str = "", **steps: str):  # type: ignore[no-untyped-def]
    return make_job(tmp_path, ["P1.JPG", "P2.JPG", "P3.JPG", "P4.JPG"], extra, **steps)


def test_single_judge_rejects_into_rejected_folder(tmp_path: Path) -> None:
    job, inp, cfg = make_four(tmp_path, cull="reject_odd")
    report = do_run(job, cfg)
    assert report.ok
    assert listing(folder(job, "cull")) == ["P2.JPG", "P4.JPG", REJ]
    assert rejected(job) == ["P1.JPG", "P3.JPG"]
    link = rejected_dir(job) / "P1.JPG"
    assert link.is_symlink() and os.readlink(link) == os.path.realpath(inp / "P1.JPG")
    assert delivered(job) == ["P2.JPG", "P4.JPG"]
    stats = report.stats("cull")
    assert (stats.new, stats.rejected, stats.errors) == (2, 2, 0)
    assert report.stats("develop").new == 2


def test_raw_rejection_includes_preview_jpeg(tmp_path: Path) -> None:
    job, inp, cfg = make_job(
        tmp_path, ["P1.ARW", "P1.JPG", "P2.ARW", "P3.JPG", "P4.TIF"], cull="reject_odd"
    )
    do_run(job, cfg)
    assert rejected(job) == ["P1.ARW", "P1.JPG", "P3.JPG"]
    assert os.readlink(rejected_dir(job) / "P1.JPG") == os.path.realpath(inp / "P1.JPG")
    assert os.readlink(rejected_dir(job) / "P1.ARW") == os.path.realpath(inp / "P1.ARW")


def test_rejected_photo_is_not_evaluated_again(tmp_path: Path) -> None:
    job, _, cfg = make_four(tmp_path, cull="reject_odd")
    do_run(job, cfg)
    calls = len(RejectOdd.seen)
    second = do_run(job, cfg)
    assert len(RejectOdd.seen) == calls
    assert (second.stats("cull").new, second.stats("cull").rejected) == (0, 0)
    assert rejected(job) == ["P1.JPG", "P3.JPG"]
    assert delivered(job) == ["P2.JPG", "P4.JPG"]


def test_restore_by_moving_into_step_folder_skips_remaining_tools(tmp_path: Path) -> None:
    job, inp, cfg = make_four(tmp_path, cull='["reject_odd", "fake_a"]')
    do_run(job, cfg)
    assert (job.output / "P2.JPG").read_bytes() == (inp / "P2.JPG").read_bytes() + b"+A"
    seen = len(RejectOdd.seen)
    os.rename(rejected_dir(job) / "P1.JPG", folder(job, "cull") / "P1.JPG")
    report = do_run(job, cfg)
    assert report.ok and len(RejectOdd.seen) == seen
    assert delivered(job) == ["P1.JPG", "P2.JPG", "P4.JPG"]
    assert (job.output / "P1.JPG").read_bytes() == (inp / "P1.JPG").read_bytes()  # no +A


def test_restore_by_moving_only_the_preview_develops_the_raw(tmp_path: Path) -> None:
    job, inp, cfg = make_job(
        tmp_path, ["P1.ARW", "P1.JPG", "P2.ARW"], cull="reject_odd", develop="fake_develop"
    )
    do_run(job, cfg)
    assert delivered(job) == ["P2.tif"]
    os.rename(rejected_dir(job) / "P1.JPG", folder(job, "cull") / "P1.JPG")
    do_run(job, cfg)
    assert delivered(job) == ["P1.tif", "P2.tif"]
    assert (job.output / "P1.tif").read_bytes() == b"TIFF:" + (inp / "P1.ARW").read_bytes()


def test_restore_by_moving_the_raw(tmp_path: Path) -> None:
    job, _, cfg = make_job(
        tmp_path, ["P1.ARW", "P1.JPG", "P2.ARW"], cull="reject_odd", develop="fake_develop"
    )
    do_run(job, cfg)
    os.rename(rejected_dir(job) / "P1.ARW", folder(job, "cull") / "P1.ARW")
    do_run(job, cfg)
    assert delivered(job) == ["P1.tif", "P2.tif"]


def test_re_evaluate_by_deleting_from_rejected(tmp_path: Path) -> None:
    job, _, cfg = make_four(tmp_path, cull="reject_odd")
    do_run(job, cfg)
    RejectOdd.seen.clear()
    (rejected_dir(job) / "P1.JPG").unlink()
    do_run(job, cfg)
    assert [p.stem for p in RejectOdd.seen] == ["P1"]
    assert rejected(job) == ["P1.JPG", "P3.JPG"]  # rejected again by the same judge


def test_copy_instead_of_move_counts_as_restored(tmp_path: Path) -> None:
    job, inp, cfg = make_four(tmp_path, cull="reject_odd")
    do_run(job, cfg)
    shutil.copy(rejected_dir(job) / "P3.JPG", folder(job, "cull") / "P3.JPG")
    assert (rejected_dir(job) / "P3.JPG").exists()
    do_run(job, cfg)
    assert delivered(job) == ["P2.JPG", "P3.JPG", "P4.JPG"]
    assert (job.output / "P3.JPG").read_bytes() == (inp / "P3.JPG").read_bytes()


def test_rejection_in_a_later_step_links_the_step_input(tmp_path: Path) -> None:
    job, _, cfg = make_job(
        tmp_path, ["P1.ARW", "P2.ARW"], develop="fake_develop", local="reject_odd"
    )
    do_run(job, cfg)
    assert delivered(job) == ["P2.tif"]
    assert rejected(job, "local") == ["P1.tif"]
    link = rejected_dir(job, "local") / "P1.tif"
    assert os.readlink(link) == os.path.realpath(folder(job, "develop") / "P1.tif")
    # restoring at `local` continues with the next step
    os.rename(link, folder(job, "local") / "P1.tif")
    do_run(job, cfg)
    assert delivered(job) == ["P1.tif", "P2.tif"]


def test_mixed_list_processor_runs_only_on_survivors(tmp_path: Path) -> None:
    job, _, cfg = make_four(tmp_path, local='["reject_odd", "recorder"]')
    do_run(job, cfg)
    assert sorted(c.photo_id for c in Recorder.calls) == ["P2", "P4"]
    assert rejected(job, "local") == ["P1.JPG", "P3.JPG"]


def test_mixed_list_judge_sees_processed_file_and_earlier_scores(tmp_path: Path) -> None:
    job, inp, cfg = make_four(tmp_path, local='["fake_a", "score_spy"]')
    do_run(job, cfg)
    stems = [s for s, _, _ in ScoreSpy.seen]
    assert stems == ["P1", "P2", "P3", "P4"]
    for stem, _, content in ScoreSpy.seen:
        assert content == (inp / f"{stem}.JPG").read_bytes() + b"+A"


def test_scores_of_an_earlier_judge_reach_a_later_judge(tmp_path: Path) -> None:
    job, _, cfg = make_four(tmp_path, local='["reject_odd", "score_spy"]')
    do_run(job, cfg)
    assert [(s, scores) for s, scores, _ in ScoreSpy.seen] == [
        ("P2", {"odd": 0.0}),
        ("P4", {"odd": 0.0}),
    ]


def test_scores_of_a_processing_tool_reach_a_later_judge(tmp_path: Path) -> None:
    job, _, cfg = make_four(tmp_path, local='["scorer", "score_spy"]')
    do_run(job, cfg)
    assert all(scores == {"quality": 0.5} for _, scores, _ in ScoreSpy.seen)


def test_group_judge_gets_the_whole_surviving_batch_once(tmp_path: Path) -> None:
    job, inp, cfg = make_four(tmp_path, cull='["reject_odd", "keep_first"]')
    do_run(job, cfg)
    assert GroupKeepFirst.batches == [["P2", "P4"]]
    assert rejected(job) == ["P1.JPG", "P3.JPG", "P4.JPG"]
    assert delivered(job) == ["P2.JPG"]
    # photos added later form a new batch
    for name in ("P6.JPG", "P8.JPG"):
        (inp / name).write_bytes(b"new")
        os.symlink(inp / name, folder(job, "import") / name)
    do_run(job, cfg)
    assert GroupKeepFirst.batches == [["P2", "P4"], ["P6", "P8"]]
    assert delivered(job) == ["P2.JPG", "P6.JPG"]


def test_single_judge_exception_is_a_per_photo_error(tmp_path: Path) -> None:
    job, _, cfg = make_four(tmp_path, '[options.boom_judge]\nfail_id = "P2"\n', cull="boom_judge")
    report = do_run(job, cfg)
    assert not report.ok
    assert [(p.step, p.photo) for p in report.problems] == [("cull", "P2")]
    assert "judge boom" in report.problems[0].message
    assert report.stats("cull").errors == 1
    assert delivered(job) == ["P1.JPG", "P3.JPG", "P4.JPG"]
    assert "P2.JPG" not in listing(folder(job, "cull")) and rejected(job) == []
    # the photo is retried on the next run (it stayed at its position)
    again = do_run(job, cfg)
    assert [p.photo for p in again.problems] == ["P2"]


def test_group_judge_failure_is_reported_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    job, _, cfg = make_four(tmp_path, cull='["reject_odd", "boom_group"]')
    with caplog.at_level("ERROR", logger="nightlab"):
        report = do_run(job, cfg)
    assert [(p.step, p.photo, p.message) for p in report.problems] == [
        ("cull", "-", "judge boom_group failed for 2 photos: group boom")
    ]
    assert report.error_count == 1
    assert report.stats("cull").errors == 2  # the photos stay and are retried
    assert len([r for r in caplog.records if r.levelname == "ERROR"]) == 1
    assert delivered(job) == []
    assert rejected(job) == ["P1.JPG", "P3.JPG"]  # already rejected by the earlier judge
    assert listing(folder(job, "cull")) == [REJ]  # P2 and P4 stay at their position
    # the failure repeats, and is reported once again, on the next run
    again = do_run(job, cfg)
    assert [p.message for p in again.problems] == [
        "judge boom_group failed for 2 photos: group boom"
    ]


def test_judge_that_does_not_accept_the_kind_keeps_the_photo(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["P1.ARW", "P2.JPG"], cull="raw_only_reject")
    report = do_run(job, cfg)
    assert rejected(job) == ["P1.ARW"]
    assert delivered(job) == ["P2.JPG"]
    assert any("does not accept" in w for w in report.warnings)


def test_clean_empties_rejected_without_following_symlinks(tmp_path: Path) -> None:
    job, inp, cfg = make_four(tmp_path, cull="reject_odd")
    do_run(job, cfg)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("precious")
    os.symlink(outside, rejected_dir(job) / "evil")
    clean_job(job, [], True, None)
    assert listing(folder(job, "cull")) == []
    assert (outside / "keep.txt").read_text() == "precious"
    assert sorted(p.name for p in inp.iterdir()) == ["P1.JPG", "P2.JPG", "P3.JPG", "P4.JPG"]


def test_clean_with_a_symlinked_rejected_folder(tmp_path: Path) -> None:
    job, _, _ = make_four(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("precious")
    os.symlink(outside, rejected_dir(job))
    clean_job(job, [], True, None)
    assert (outside / "keep.txt").read_text() == "precious"
    assert not rejected_dir(job).exists() and not rejected_dir(job).is_symlink()


def test_sweep_stale_never_touches_rejected(tmp_path: Path) -> None:
    job, _, cfg = make_four(tmp_path, cull="reject_odd")
    do_run(job, cfg)
    (rejected_dir(job) / ".tmp-keepme12").write_text("x")
    (folder(job, "cull") / ".tmp-stale_01").write_text("x")
    sweep_stale(job)
    assert (rejected_dir(job) / ".tmp-keepme12").exists()
    assert not (folder(job, "cull") / ".tmp-stale_01").exists()
    assert rejected(job) == ["P1.JPG", "P3.JPG"]


def test_dry_run_does_not_execute_judges(tmp_path: Path) -> None:
    job, _, cfg = make_four(tmp_path, cull="reject_odd")
    report = do_run(job, cfg, dry_run=True)
    assert RejectOdd.seen == []
    stats = report.stats("cull")
    assert stats.new == 4 and stats.rejected is None
    assert "?" in report.render_table().splitlines()[2]
    assert not rejected_dir(job).exists() and listing(folder(job, "cull")) == []
    assert report.stats("develop").new == 4  # photos advance virtually


def test_job_without_rejected_folders_and_with_old_report_still_works(tmp_path: Path) -> None:
    job, _, cfg = make_four(tmp_path, cull="reject_odd")
    job.report_path.write_text('{"finished_at": "2025-01-01T00:00:00+00:00", "steps": []}\n')
    assert not rejected_dir(job).exists()
    report = do_run(job, cfg)
    assert report.ok and rejected(job) == ["P1.JPG", "P3.JPG"]


def test_two_runs_with_new_photos_keep_old_rejections(tmp_path: Path) -> None:
    job, inp, cfg = make_four(tmp_path, cull="reject_odd")
    do_run(job, cfg)
    (inp / "P5.JPG").write_bytes(b"five")
    os.symlink(inp / "P5.JPG", folder(job, "import") / "P5.JPG")
    do_run(job, cfg)
    assert rejected(job) == ["P1.JPG", "P3.JPG", "P5.JPG"]


def test_judge_returning_garbage_is_a_photo_error(tmp_path: Path) -> None:
    job, _, cfg = make_four(tmp_path, cull="bad_judge")
    report = do_run(job, cfg)
    assert sorted(p.photo for p in report.problems) == ["P1", "P2", "P3", "P4"]
    assert "must return a Verdict" in report.problems[0].message
    assert delivered(job) == []


def test_group_judge_without_a_verdict_fails_that_photo_only(tmp_path: Path) -> None:
    job, _, cfg = make_four(tmp_path, cull="forgetful_group")
    report = do_run(job, cfg)
    assert [p.photo for p in report.problems] == ["P4"]
    assert "no verdict" in report.problems[0].message
    assert delivered(job) == ["P1.JPG", "P2.JPG", "P3.JPG"]


def test_rejected_folder_that_is_a_symlink_is_refused(tmp_path: Path) -> None:
    job, _, cfg = make_four(tmp_path, cull="reject_odd")
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, rejected_dir(job))
    report = do_run(job, cfg)
    assert sorted(p.photo for p in report.problems) == ["P1", "P3"]
    assert "symlink" in report.problems[0].message
    assert list(outside.iterdir()) == []
    assert delivered(job) == ["P2.JPG", "P4.JPG"]


def test_group_judge_returning_a_non_mapping_fails_the_group(tmp_path: Path) -> None:
    job, _, cfg = make_four(tmp_path, cull="not_a_mapping_group")
    report = do_run(job, cfg)
    assert [p.photo for p in report.problems] == ["-"]
    assert "failed for 4 photos" in report.problems[0].message
    assert "mapping" in report.problems[0].message
    assert report.stats("cull").errors == 4
    assert delivered(job) == []


def test_a_photo_rejected_at_a_later_step_is_a_candidate_nowhere(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["P2.JPG", "P3.JPG"], cull="none")
    # P3 carries a rejection of step `local`, but its other files lag behind in 01_import
    (folder(job, "local") / "_rejected").mkdir()
    os.symlink(tmp_path / "in" / "P3.JPG", folder(job, "local") / "_rejected" / "P3.JPG")
    report = do_run(job, cfg)
    assert report.ok and delivered(job) == ["P2.JPG"]
    assert listing(folder(job, "cull")) == ["P2.JPG"]
    assert listing(folder(job, "develop")) == ["P2.JPG"]
    assert sorted(report.rejected) == ["P3"]


def test_only_a_rejection_at_cull_links_the_preview_jpeg(tmp_path: Path) -> None:
    job, inp, cfg = make_job(tmp_path, ["P1.ARW", "P1.JPG", "P2.ARW", "P2.JPG"], local="reject_odd")
    do_run(job, cfg)
    assert rejected(job, "local") == ["P1.ARW"]  # the working file only
    assert os.readlink(rejected_dir(job, "local") / "P1.ARW") == os.path.realpath(inp / "P1.ARW")
    cull_job, _, cull_cfg = make_job(tmp_path / "again", ["P1.ARW", "P1.JPG"], cull="reject_odd")
    do_run(cull_job, cull_cfg)
    assert rejected(cull_job) == ["P1.ARW", "P1.JPG"]


def test_user_placed_symlink_to_another_file_is_used_as_is(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["P1.ARW", "P1.JPG"], cull="none", develop="none")
    # the user swaps the engine's link for an externally edited JPEG before the next steps
    for link in folder(job, "cull").iterdir():
        link.unlink()
    edited = tmp_path / "edited" / "P1.JPG"
    edited.parent.mkdir()
    edited.write_bytes(b"externally edited")
    os.symlink(edited, folder(job, "cull") / "P1.JPG")
    do_run(job, cfg)
    assert delivered(job) == ["P1.JPG"]
    assert (job.output / "P1.JPG").read_bytes() == b"externally edited"


def test_symlink_to_a_source_file_selects_the_best_source(tmp_path: Path) -> None:
    job, inp, cfg = make_job(tmp_path, ["P1.ARW", "P1.JPG"], cull="none", develop="fake_develop")
    for link in folder(job, "cull").iterdir():
        link.unlink()
    os.symlink(inp / "P1.JPG", folder(job, "cull") / "P1.JPG")  # only the preview is placed
    do_run(job, cfg)
    assert delivered(job) == ["P1.tif"]  # the RAW was developed


class NumberHintJudge(_Judge):
    """A plugin bug: a verdict hint that is not a string."""

    name = "number_hint_judge"

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        return Verdict(keep=True, hints=[123])  # type: ignore[list-item]


class BytesHintTool(_Base):
    """A plugin bug: a context hint that is not a string."""

    name = "bytes_hint_tool"
    steps = EDIT_STEPS

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        ctx.add_hint(b"not text")  # type: ignore[arg-type]
        out = self._out(input_path, out_dir)
        out.write_bytes(input_path.read_bytes())
        return out


@pytest.mark.parametrize(("tool", "step"), [(NumberHintJudge, "cull"), (BytesHintTool, "local")])
def test_non_string_hints_do_not_break_the_report(tmp_path: Path, tool: type, step: str) -> None:
    inp = make_input(tmp_path / "in", ["A.JPG"])
    cfg = write_config(tmp_path / "cfg.toml", **{step: tool.name})
    registry = make_registry(tool)
    config = load_config(cfg)
    validate(config, registry)
    job = create_job(tmp_path / "out", inp, cfg, config, registry)
    report = run(job, load_config(cfg), registry)
    report.render(True)  # must not raise
    assert [p.photo for p in report.problems] == ["A"]
    assert "hint" in report.problems[0].message


def test_restore_by_copying_the_preview_develops_the_raw(tmp_path: Path) -> None:
    job, inp, cfg = make_job(
        tmp_path, ["P1.ARW", "P1.JPG", "P2.ARW"], cull="reject_odd", develop="fake_develop"
    )
    do_run(job, cfg)
    assert delivered(job) == ["P2.tif"]
    # cp and file managers follow the link: the step folder gets a real copy of the JPEG
    shutil.copy(rejected_dir(job) / "P1.JPG", folder(job, "cull") / "P1.JPG")
    do_run(job, cfg)
    assert delivered(job) == ["P1.tif", "P2.tif"]
    assert (job.output / "P1.tif").read_bytes() == b"TIFF:" + (inp / "P1.ARW").read_bytes()


def test_an_edited_preview_of_the_same_size_is_used_as_it_is(tmp_path: Path) -> None:
    job, inp, cfg = make_job(
        tmp_path, ["P1.ARW", "P1.JPG", "P2.ARW"], cull="reject_odd", develop="fake_develop"
    )
    do_run(job, cfg)
    edited = (inp / "P1.JPG").read_bytes()[:-1] + b"!"  # same size, other content
    (folder(job, "cull") / "P1.JPG").write_bytes(edited)
    do_run(job, cfg)
    assert delivered(job) == ["P1.JPG", "P2.tif"]
    assert (job.output / "P1.JPG").read_bytes() == edited

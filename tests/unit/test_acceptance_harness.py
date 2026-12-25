"""The acceptance harness itself, on a tiny synthetic test set (no private photos)."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from tests.acceptance import harness
from tests.acceptance.harness import Expectation, Outcome
from tests.unit.test_crop_level import horizon_scene

MANIFEST = """
[[photo]]
id = "sharp"
keep = true
level_deg = 0

[[photo]]
id = "soft"
keep = false
reject_tool = "blur"

[[photo]]
id = "tilted"
level_deg = 2.0
level_tol = 0.5
known_issue = 7

[[photo]]
id = "prose-only"
expect = "kept"
"""


def _write(path: Path, image: Any) -> None:
    assert cv2.imwrite(str(path), image)


@pytest.fixture
def testset(tmp_path: Path) -> Path:
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 255, (400, 600, 3), dtype=np.uint8)
    flat = np.full((400, 600, 3), 128, dtype=np.uint8)
    (tmp_path / "input").mkdir()
    _write(tmp_path / "input" / "sharp.jpg", noise)
    _write(tmp_path / "input" / "soft.jpg", cv2.GaussianBlur(noise, (0, 0), 25) // 2 + flat // 2)
    _write(tmp_path / "input" / "tilted.jpg", (horizon_scene(2.0) // 257).astype(np.uint8))
    (tmp_path / harness.MANIFEST).write_text(MANIFEST, encoding="utf-8")
    return tmp_path


def test_only_entries_with_structured_fields_are_loaded(testset: Path) -> None:
    exps = harness.load_expectations(testset)
    assert [e.id for e in exps] == ["sharp", "soft", "tilted"]
    soft = exps[1]
    assert (soft.keep, soft.reject_tool, soft.level_tol) == (False, "blur", 0.5)
    assert exps[2].known_issue == 7


@pytest.mark.parametrize(
    "line",
    [
        'keep = "yes"',
        "keep = true\nreject_tool = 'blur'",
        "level_deg = 'x'",
        "level_deg = 1\nknown_issue = 1.5",
    ],
)
def test_malformed_fields_are_rejected(tmp_path: Path, line: str) -> None:
    (tmp_path / harness.MANIFEST).write_text(f'[[photo]]\nid = "a"\n{line}\n')
    with pytest.raises(ValueError, match="a:"):
        harness.load_expectations(tmp_path)


def test_judges_run_on_the_set_and_agree_with_the_manifest(testset: Path) -> None:
    exps = harness.load_expectations(testset)
    names = harness.usable_judges(exps)
    outcomes = harness.run_judges(harness.input_photos(testset), names)
    assert names == ["blur"]
    assert outcomes["soft"].rejected_by == "blur"
    assert outcomes["sharp"].rejected_by is None
    assert [harness.cull_problem(e, outcomes[e.id]) for e in exps] == [None, None, None]


def test_level_estimate_of_a_tilted_and_a_flat_photo(testset: Path, tmp_path: Path) -> None:
    photos = harness.input_photos(testset)
    angle, _ = harness.level_angle(harness.level_input(photos["tilted"], tmp_path))
    assert angle == pytest.approx(2.0, abs=0.5)
    flat, _ = harness.level_angle(harness.level_input(photos["sharp"], tmp_path))
    assert flat == 0.0


def test_cull_mismatch_is_one_readable_line() -> None:
    kept = Outcome(scores={"sharpness": 12.34})
    rejected = Outcome("exposure", "too dark", {"mean_luma": 9.0})
    expect_reject = Expectation("p1", keep=False, reject_tool="blur")
    assert harness.cull_problem(expect_reject, kept) == (
        "p1: expected rejected by blur, got kept [sharpness=12.3]"
    )
    assert harness.cull_problem(expect_reject, rejected) == (
        "p1: expected rejected by blur, got rejected by exposure (too dark) [mean_luma=9]"
    )
    assert harness.cull_problem(Expectation("p2", keep=True), rejected) == (
        "p2: expected kept, got rejected by exposure (too dark) [mean_luma=9]"
    )
    assert harness.cull_problem(Expectation("p3", keep=False), rejected) is None


def test_level_mismatch_is_one_readable_line() -> None:
    exp = Expectation("p1", level_deg=2.0, level_tol=0.5)
    assert harness.level_problem(exp, 2.4, 0.9) is None
    assert harness.level_problem(exp, 0.0, None) == (
        "p1: expected level +2.0 deg (tol 0.5), got +0.0 deg (no horizon)"
    )


def test_report_check_matches_names_with_a_date_prefix() -> None:
    report = {
        "last_run": {"applied": {"2026-01-02-a": {}, "2026-01-02-b": {}}, "scores": {}},
        "rejected": {"2026-01-02-b": {"step": "cull", "tool": "blur", "reason": "blurry"}},
    }
    assert harness.report_problem(Expectation("a", keep=True), report) is None
    assert harness.report_problem(Expectation("b", keep=False, reject_tool="blur"), report) is None
    assert "got rejected" not in (harness.report_problem(Expectation("b", keep=True), report) or "")
    assert harness.report_problem(Expectation("b", keep=True), report) == (
        "b: expected kept, report has it rejected by cull/blur (blurry)"
    )
    assert harness.report_problem(Expectation("a", keep=False), report) == (
        "a: expected rejected by any judge, report has it kept"
    )
    assert harness.report_problem(Expectation("zz", keep=True), report) == "zz: not in the report"


def test_a_photo_rejected_earlier_is_not_seen_by_duplicates(testset: Path) -> None:
    (testset / "input" / "soft2.jpg").write_bytes((testset / "input" / "soft.jpg").read_bytes())
    photos = harness.input_photos(testset)
    outcomes = harness.run_judges(photos, ["blur", "duplicates"])
    assert outcomes["soft"].rejected_by == outcomes["soft2"].rejected_by == "blur"
    (testset / "input" / "sharp2.jpg").write_bytes((testset / "input" / "sharp.jpg").read_bytes())
    outcomes = harness.run_judges(harness.input_photos(testset), ["blur", "duplicates"])
    assert [outcomes[s].rejected_by for s in ("sharp", "sharp2")] == [None, "duplicates"]


def test_a_failing_judge_drops_only_that_photo(
    testset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = harness.JUDGES["blur"].judge  # type: ignore[union-attr]

    def judge(photo: Any, ctx: Any) -> Any:
        if photo.stem == "sharp":
            raise RuntimeError("boom")
        return real(photo, ctx)

    monkeypatch.setattr(harness.JUDGES["blur"], "judge", judge)
    outcomes = harness.run_judges(harness.input_photos(testset), ["blur"])
    assert (outcomes["sharp"].rejected_by, outcomes["sharp"].reason) == (
        "error",
        "blur failed: boom",
    )
    assert outcomes["soft"].rejected_by == "blur"


def test_known_issue_check_defaults_to_the_level_check_when_there_is_a_level(
    testset: Path,
) -> None:
    exps = {e.id: e for e in harness.load_expectations(testset)}
    assert (exps["soft"].known_issue_check, exps["tilted"].known_issue_check) == ("cull", "level")


@pytest.mark.parametrize(
    "fields", ["keep = false\nreject_tool = 'nope'", "keep = true\nknown_issue_check = 'x'"]
)
def test_unknown_judge_and_check_names_are_rejected(tmp_path: Path, fields: str) -> None:
    (tmp_path / harness.MANIFEST).write_text(f'[[photo]]\nid = "a"\n{fields}\n')
    with pytest.raises(ValueError, match="a:"):
        harness.load_expectations(tmp_path)


def test_hint_photo_names_count_for_the_report_match() -> None:
    report = {"last_run": {"hints": [{"photo": "2026-a"}]}, "rejected": {}}
    assert harness.report_problem(Expectation("a", keep=True), report) is None


def test_series_runs_only_when_named_and_after_duplicates() -> None:
    named = [Expectation("a", keep=False, reject_tool="series")]
    both = [*named, Expectation("b", keep=False, reject_tool="duplicates")]
    assert harness.usable_judges(named) == ["blur", "series"]
    assert harness.usable_judges(both) == ["blur", "duplicates", "series"]


def test_series_does_not_take_the_duplicates_rejection(testset: Path) -> None:
    (testset / "input" / "sharp2.jpg").write_bytes((testset / "input" / "sharp.jpg").read_bytes())
    outcomes = harness.run_judges(harness.input_photos(testset), ["blur", "duplicates", "series"])
    assert outcomes["sharp2"].rejected_by == "duplicates"


def test_a_judge_error_is_never_a_correct_rejection() -> None:
    outcome = Outcome("error", "blur failed: boom")
    line = "p1: a judge failed (blur failed: boom), not a verdict"
    assert harness.cull_problem(Expectation("p1", keep=False), outcome) == line


def test_known_issue_check_needs_a_known_issue(tmp_path: Path) -> None:
    (tmp_path / harness.MANIFEST).write_text(
        '[[photo]]\nid = "a"\nkeep = true\nknown_issue_check = "cull"\n'
    )
    with pytest.raises(ValueError, match="a: known_issue_check needs known_issue"):
        harness.load_expectations(tmp_path)

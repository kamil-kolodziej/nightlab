"""The persistent `groups` section of report.json."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from nightlab.config import load_config, validate
from nightlab.engine import run
from nightlab.job import Job, create_job
from nightlab.plugin import JudgeInput, ToolContext, Verdict
from nightlab.report import RunReport, clean_groups
from nightlab.tools.ranking import group_details
from tests.fakes import _Judge, make_registry
from tests.helpers import make_input, write_config


class PrefixGroups(_Judge):
    """Groups the photos by their first letter; groups of two or more keep the first stem."""

    name = "prefix_groups"
    group = True
    steps = frozenset({"cull"})

    def judge_group(self, photos: Sequence[JudgeInput], ctx: ToolContext) -> Mapping[str, Verdict]:
        verdicts: dict[str, Verdict] = {}
        for letter in sorted({p.stem[0] for p in photos}):
            stems = sorted(p.stem for p in photos if p.stem[0] == letter)
            if len(stems) < 2:
                verdicts[stems[0]] = Verdict(keep=True)
                continue
            details = group_details("series", stems, stems[:1], stems[0])
            for stem in stems:
                verdicts[stem] = (
                    Verdict(keep=True, details=details)
                    if stem == stems[0]
                    else Verdict(keep=False, reason=f"{stem} is an alternative", details=details)
                )
        return verdicts


def make(tmp_path: Path, names: list[str]) -> tuple[Job, Path, Path]:
    inp = make_input(tmp_path / "in", names)
    cfg = write_config(tmp_path / "cfg.toml", cull="prefix_groups")
    registry = make_registry(PrefixGroups)
    config = load_config(cfg)
    validate(config, registry)
    return create_job(tmp_path / "out", inp, cfg, config, registry), inp, cfg


def go(job: Job, cfg: Path) -> dict[str, Any]:
    run(job, load_config(cfg), make_registry(PrefixGroups))
    data: dict[str, Any] = json.loads(job.report_path.read_text())
    return data


def test_a_judged_group_is_recorded_with_its_rejection_reasons(tmp_path: Path) -> None:
    job, _, cfg = make(tmp_path, ["A1.JPG", "A2.JPG", "A3.JPG", "B1.JPG"])
    data = go(job, cfg)
    assert data["groups"] == {
        "series:A1": {
            "kind": "series",
            "step": "cull",
            "tool": "prefix_groups",
            "members": ["A1", "A2", "A3"],
            "kept": ["A1"],
            "best": "A1",
            "reasons": {"A2": "A2 is an alternative", "A3": "A3 is an alternative"},
            "run_started": data["last_run"]["started"],
        }
    }


def test_a_later_run_keeps_untouched_groups_and_adds_the_new_ones(tmp_path: Path) -> None:
    job, inp, cfg = make(tmp_path, ["A1.JPG", "A2.JPG", "B1.JPG", "B2.JPG"])
    first = go(job, cfg)["groups"]
    assert sorted(first) == ["series:A1", "series:B1"]
    (inp / "C1.JPG").write_bytes(b"c1")
    (inp / "C2.JPG").write_bytes(b"c2")
    for name in ("C1.JPG", "C2.JPG"):
        (job.step_dir("import") / name).symlink_to(inp / name)
    second = go(job, cfg)["groups"]
    assert sorted(second) == ["series:A1", "series:B1", "series:C1"]
    assert second["series:A1"] == first["series:A1"]  # not touched this run: stays
    assert second["series:B1"] == first["series:B1"]
    assert second["series:C1"]["members"] == ["C1", "C2"]


def test_a_group_judged_again_replaces_its_entry() -> None:
    old = {
        "kind": "series",
        "step": "cull",
        "tool": "series",
        "members": ["A1", "A2"],
        "kept": ["A1"],
        "best": "A1",
        "reasons": {"A2": "series: alternative to A1"},
    }
    other = {**old, "members": ["B1", "B2"], "best": "B1", "kept": ["B1"], "reasons": {}}
    report = RunReport(previous={"groups": {"series:A1": old, "series:B1": other}})
    details = group_details("series", ["A1", "A2", "A3"], ["A3"], "A3")
    report.add_group_member("cull", "series", "A1", details, "series: alternative to A3")
    report.add_group_member("cull", "series", "A2", details, "series: alternative to A3")
    report.add_group_member("cull", "series", "A3", details, "")
    groups = report.to_dict()["groups"]
    assert groups["series:B1"] == other  # not judged again: stays
    assert groups["series:A1"] == {
        "kind": "series",
        "step": "cull",
        "tool": "series",
        "members": ["A1", "A2", "A3"],
        "kept": ["A3"],
        "best": "A3",
        "reasons": {"A1": "series: alternative to A3", "A2": "series: alternative to A3"},
        "run_started": report.started.isoformat(timespec="seconds"),
    }


def test_a_series_and_a_duplicates_group_with_one_first_photo_do_not_collide() -> None:
    report = RunReport()
    for kind, tool in (("series", "series"), ("duplicates", "duplicates")):
        report.add_group_member(
            "cull", tool, "A1", group_details(kind, ["A1", "A2"], ["A1"], "A1"), ""
        )
    assert sorted(report.to_dict()["groups"]) == ["duplicates:A1", "series:A1"]


def test_details_that_do_not_describe_a_group_are_ignored() -> None:
    report = RunReport()
    report.add_group_member("cull", "plugin", "A1", {"group_key": 3, "members": "x"}, "")
    report.add_group_member("cull", "plugin", "A2", {"reason": "sharp"}, "")
    assert "groups" not in report.to_dict()


def test_groups_stay_when_none_of_their_photos_is_in_the_job_any_more() -> None:
    record = {
        "kind": "duplicates",
        "step": "cull",
        "tool": "duplicates",
        "members": ["A1", "A2"],
        "kept": ["A2"],
        "best": "A2",
        "reasons": {"A1": "duplicate of A2"},
    }
    report = RunReport(previous={"groups": {"duplicates:A1": record}})
    assert report.to_dict()["groups"] == {"duplicates:A1": record}


def test_no_group_judge_means_no_groups_section(tmp_path: Path) -> None:
    inp = make_input(tmp_path / "in", ["P1.JPG"])
    cfg = write_config(tmp_path / "cfg.toml")
    registry = make_registry()
    config = load_config(cfg)
    validate(config, registry)
    job = create_job(tmp_path / "out", inp, cfg, config, registry)
    run(job, load_config(cfg), registry)
    assert "groups" not in json.loads(job.report_path.read_text())


def test_an_unusable_groups_section_is_dropped_with_the_rest_kept(tmp_path: Path) -> None:
    job, _, cfg = make(tmp_path, ["A1.JPG", "A2.JPG"])
    go(job, cfg)
    data = json.loads(job.report_path.read_text())
    data["groups"] = {"series:X1": {"kind": 3}, "series:A1": data["groups"]["series:A1"]}
    job.report_path.write_text(json.dumps(data))
    assert sorted(go(job, cfg)["groups"]) == ["series:A1"]


def test_applied_entries_do_not_repeat_the_group_lists(tmp_path: Path) -> None:
    job, _, cfg = make(tmp_path, ["A1.JPG", "A2.JPG"])
    applied = go(job, cfg)["last_run"]["applied"]
    for stem in ("A1", "A2"):
        assert applied[stem]["cull"]["prefix_groups"] == {
            "group_key": "A1",
            "group_kind": "series",
            "best": "A1",
        }


def test_the_last_judge_of_a_step_wins_a_shared_key() -> None:
    report = RunReport()
    first = group_details("series", ["A1", "A2", "A3"], ["A1", "A2"], "A1")
    for stem, reason in (("A1", ""), ("A2", ""), ("A3", "series: alternative to A1")):
        report.add_group_member("cull", "series", stem, first, reason)
    second = group_details("series", ["A1", "A2"], ["A2"], "A2")
    report.add_group_member("cull", "vlm_series", "A1", second, "vlm series: alternative to A2")
    report.add_group_member("cull", "vlm_series", "A2", second, "")
    group = report.to_dict()["groups"]["series:A1"]
    assert group["tool"] == "vlm_series"
    assert (group["members"], group["kept"], group["best"]) == (["A1", "A2"], ["A2"], "A2")
    assert group["reasons"] == {"A1": "vlm series: alternative to A2"}


def test_scene_bests_of_one_judge_do_not_replace_each_other() -> None:
    report = RunReport()
    members, kept = ["A1", "A2", "A3", "A4"], ["A2", "A4"]
    for stem, best, reason in (("A1", "A2", "no"), ("A2", "A2", ""), ("A4", "A4", "")):
        details = group_details("series", members, kept, best)
        report.add_group_member("cull", "vlm_series", stem, details, reason)
    group = report.to_dict()["groups"]["series:A1"]
    assert group["best"] == "A2" and group["reasons"] == {"A1": "no"}


@pytest.mark.parametrize("change", [{"kind": "burst"}, {"best": "Z9"}])
def test_a_record_with_an_unknown_kind_or_a_foreign_best_is_dropped(
    change: dict[str, str],
) -> None:
    good = {
        "kind": "series",
        "step": "cull",
        "tool": "series",
        "members": ["A1", "A2"],
        "kept": ["A1"],
        "best": "A1",
        "reasons": {},
        "run_started": "2026-01-02T03:04:05+01:00",
    }
    groups, dropped = clean_groups({"series:A1": good, "series:B1": {**good, **change}})
    assert groups == {"series:A1": good} and dropped == 1


def test_a_record_without_a_run_start_is_dropped() -> None:
    record = {
        "kind": "series",
        "step": "cull",
        "tool": "series",
        "members": ["A1", "A2"],
        "kept": ["A1"],
        "best": "A1",
        "reasons": {},
    }
    assert clean_groups({"series:A1": record}) == ({}, 1)


def test_a_rejected_member_judged_again_alone_leaves_the_old_group(tmp_path: Path) -> None:
    job, _, cfg = make(tmp_path, ["A1.JPG", "A2.JPG", "A3.JPG"])
    first = go(job, cfg)["groups"]["series:A1"]
    (job.step_dir("cull") / "_rejected" / "A2.JPG").unlink()
    second = go(job, cfg)["groups"]["series:A1"]
    assert second == {**first, "members": ["A1", "A3"], "reasons": {"A3": "A3 is an alternative"}}


def earlier_group(members: list[str], best: str) -> dict[str, Any]:
    return {
        "kind": "series",
        "step": "cull",
        "tool": "series",
        "members": members,
        "kept": [best],
        "best": best,
        "reasons": {m: f"series: alternative to {best}" for m in members if m != best},
        "run_started": "2026-01-02T03:04:05+01:00",
    }


def test_a_group_whose_best_is_processed_again_is_dropped() -> None:
    record = earlier_group(["A1", "A2", "A3"], "A2")
    report = RunReport(previous={"groups": {"series:A1": record}})
    report.mark_processed("A2", "cull")
    assert "groups" not in report.to_dict()


def test_a_group_left_with_fewer_than_two_members_is_dropped() -> None:
    record = earlier_group(["A1", "A2"], "A1")
    report = RunReport(previous={"groups": {"series:A1": record}})
    report.mark_processed("A2", "cull")
    assert "groups" not in report.to_dict()


def test_a_group_nothing_was_removed_from_stays_as_it_is() -> None:
    single = earlier_group(["A1"], "A1")  # not written by nightlab, but readable
    other_step = earlier_group(["B1", "B2"], "B1")
    previous = {"series:A1": single, "series:B1": other_step}
    report = RunReport(previous={"groups": previous})
    report.mark_processed("B2", "develop")
    report.mark_processed("C1", "cull")
    assert report.to_dict()["groups"] == previous


def test_a_photo_passed_through_by_a_none_step_leaves_its_group(tmp_path: Path) -> None:
    job, _, cfg = make(tmp_path, ["A1.JPG", "A2.JPG", "A3.JPG"])
    first = go(job, cfg)
    (job.step_dir("cull") / "_rejected" / "A2.JPG").unlink()
    second = go(job, write_config(tmp_path / "none.toml", cull="none"))
    assert second["groups"]["series:A1"]["members"] == ["A1", "A3"]
    assert "A2" not in second["last_run"]["applied"]
    assert second["last_run"]["applied"]["A3"] == first["last_run"]["applied"]["A3"]


def test_the_partial_report_of_an_interrupted_run_trims_the_group_too(tmp_path: Path) -> None:
    job, _, cfg = make(tmp_path, ["A1.JPG", "A2.JPG", "A3.JPG"])
    go(job, cfg)
    (job.step_dir("cull") / "_rejected" / "A2.JPG").unlink()
    interrupting = write_config(
        tmp_path / "interrupting.toml", cull="prefix_groups", develop="interrupter"
    )
    with pytest.raises(KeyboardInterrupt):
        go(job, interrupting)
    data = json.loads(job.report_path.read_text())
    assert data["last_run"]["interrupted"] is True
    assert data["groups"]["series:A1"]["members"] == ["A1", "A3"]


def judged_again(previous: dict[str, Any], processed: list[str], group: list[str]) -> RunReport:
    """A later cull run that takes up `processed` and judges `group` (if any) as one series."""
    report = RunReport(previous={"groups": previous})
    for name in processed:
        report.mark_processed(name, "cull")
    if group:
        details = group_details("series", group, group[:1], group[0])
        for name in group:
            report.add_group_member("cull", "series", name, details, "")
    return report


def test_a_new_group_does_not_replace_the_members_left_in_an_earlier_one() -> None:
    record = earlier_group(["A1", "A2", "A3", "A4"], "A3")
    second = judged_again({"series:A1": record}, ["A1"], []).to_dict()["groups"]
    groups = judged_again(second, ["A1", "A5"], ["A1", "A5"]).to_dict()["groups"]
    assert sorted(groups) == ["series:A1", "series:A2"]
    assert groups["series:A1"]["members"] == ["A1", "A5"]
    assert groups["series:A2"] == second["series:A1"]


def test_a_part_of_a_group_judged_again_leaves_the_rest_under_a_new_key() -> None:
    record = earlier_group(["A1", "A2", "A3", "A4"], "A3")
    groups = judged_again({"series:A1": record}, ["A1", "A2"], ["A1", "A2"]).to_dict()["groups"]
    assert sorted(groups) == ["series:A1", "series:A3"]
    assert groups["series:A1"]["members"] == ["A1", "A2"]
    assert groups["series:A3"] == {
        **record,
        "members": ["A3", "A4"],
        "reasons": {"A4": "series: alternative to A3"},
    }

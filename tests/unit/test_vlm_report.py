"""What a run reports about the VLM: applied parameters, the vlm section, console lists."""

import json
from typing import Any

import pytest

from nightlab import vlm
from nightlab.report import RunReport, StepStats
from nightlab.tools.base import ToolContext, Verdict
from nightlab.vlm import VlmProblem, VlmReport


def problem(
    photo: str = "P1", step: str = "cull", fallback: bool = False, attempt: int = 1, **kw: Any
) -> VlmProblem:
    values: dict[str, Any] = {
        "photo": photo,
        "tool": "vlm_judge",
        "step": step,
        "attempt": attempt,
        "kind": "invalid_json",
        "detail": "the answer is not valid JSON",
        "action": "kept the photo" if fallback else "retried (attempt 2 of 3)",
        "fallback": fallback,
    }
    values.update(kw)
    return VlmProblem(**values)


def report_with(problems: list[VlmProblem]) -> RunReport:
    report = RunReport()
    report.steps = [StepStats("cull", "vlm_judge", done=3, new=3, rejected=0, waiting=0)]
    report.vlm = VlmReport(model="m", requests=4, cache_hits=1, problems=problems)
    return report


# --------------------------------------------------------------- tool context
def test_context_carries_the_step_and_collects_applied_parameters() -> None:
    ctx = ToolContext(photo_id="P1", step="develop")
    assert ctx.step == "develop" and ctx.applied == {}
    ctx.add_applied({"exposure_ev": 0.5})
    ctx.add_applied({"contrast": 0.1})
    assert ctx.applied == {"exposure_ev": 0.5, "contrast": 0.1}


def test_applied_data_must_be_json_serialisable() -> None:
    ctx = ToolContext(photo_id="P1")
    with pytest.raises(ValueError, match="JSON"):
        ctx.add_applied({"bad": object()})
    with pytest.raises(ValueError, match="JSON"):
        ctx.add_applied({"nan": float("nan")})


def test_verdict_details_are_immutable_data() -> None:
    verdict = Verdict(keep=True, details={"reason": "fine"})
    assert verdict.details["reason"] == "fine"
    with pytest.raises(TypeError):
        verdict.details["x"] = 1  # type: ignore[index]
    assert Verdict(keep=True).details == {}


# ------------------------------------------------------------------- report json
def test_report_without_vlm_has_the_old_keys() -> None:
    data = RunReport().to_dict()
    assert "vlm" not in data["last_run"] and "applied" not in data["last_run"]


def test_report_json_has_vlm_and_applied_sections() -> None:
    report = report_with([problem(), problem(fallback=True, attempt=3)])
    report.applied = {"P1": {"cull": {"vlm_judge": {"technical": 7}}}}
    last = json.loads(json.dumps(report.to_dict()))["last_run"]
    assert last["vlm"]["model"] == "m" and last["vlm"]["requests"] == 4
    assert last["vlm"]["cache_hits"] == 1 and len(last["vlm"]["problems"]) == 2
    assert last["applied"]["P1"]["cull"]["vlm_judge"] == {"technical": 7}
    assert last["steps"][0]["vlm_fallbacks"] == 1


def test_steps_without_vlm_keep_their_keys_when_no_vlm_ran() -> None:
    report = RunReport()
    report.steps = [StepStats("cull", "blur")]
    assert "vlm_fallbacks" not in report.to_dict()["last_run"]["steps"][0]


# ----------------------------------------------------------------------- console
def test_table_counts_vlm_fallbacks_per_step() -> None:
    report = report_with([problem(fallback=True), problem(photo="P2", fallback=True)])
    lines = report.render_table().splitlines()
    assert lines[0].split()[-1] == "vlm"
    assert lines[1].split()[-1] == "2"


def test_table_has_no_vlm_column_without_vlm() -> None:
    report = RunReport()
    report.steps = [StepStats("cull", "blur")]
    assert "vlm" not in report.render_table()


def test_vlm_problems_are_always_printed_even_without_hints() -> None:
    report = report_with([problem(), problem(fallback=True, attempt=3)])
    for show_hints in (True, False):
        out = report.render(show_hints=show_hints)
        assert "vlm problems (2):" in out
        assert "P1" in out and "cull/vlm_judge" in out
        assert "attempt 1" in out and "retried" in out
        assert "attempt 3" in out and "fell back" in out and "kept the photo" in out


def test_vlm_problem_list_is_capped_like_the_others() -> None:
    report = report_with([problem(photo=f"P{i:02d}") for i in range(15)])
    out = report.render()
    assert "vlm problems (15):" in out
    assert "P09" in out and "P10" not in out
    assert "... 5 more in report.json" in out


def test_vlm_problem_text_is_escaped_on_the_console_but_raw_in_json() -> None:
    report = report_with([problem(photo="a\x1b[31mb", detail="bad \x07 thing")])
    out = report.render()
    assert "\x1b" not in out and "\x07" not in out
    assert "\\x1b" in out
    assert report.to_dict()["last_run"]["vlm"]["problems"][0]["photo"] == "a\x1b[31mb"


def test_no_vlm_problems_means_no_list() -> None:
    assert "vlm problems" not in report_with([]).render()


def test_vlm_module_exports_the_records() -> None:
    assert vlm.VlmProblem is VlmProblem

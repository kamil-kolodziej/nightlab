"""Judge types, scores/hints on the tool context and registry support for judges."""

import dataclasses
import logging
from pathlib import Path
from typing import Any

import pytest

import nightlab.plugin as plugin
from nightlab.cli import main
from nightlab.plugin import JudgeInput, ToolContext, Verdict
from nightlab.registry import Registry
from tests.fakes import GroupKeepFirst, RejectOdd, make_registry


def test_verdict_reject_requires_reason() -> None:
    with pytest.raises(ValueError, match="reason"):
        Verdict(keep=False)
    assert Verdict(keep=False, reason="blurry").keep is False
    assert Verdict(keep=True).reason == ""


def test_verdict_defaults_are_empty_and_immutable() -> None:
    verdict = Verdict(keep=True)
    assert dict(verdict.scores) == {} and tuple(verdict.hints) == ()
    with pytest.raises(dataclasses.FrozenInstanceError):
        verdict.keep = False  # type: ignore[misc]
    with pytest.raises(TypeError):
        verdict.scores["x"] = 1.0  # type: ignore[index]


def test_verdict_copies_its_inputs() -> None:
    scores = {"a": 1.0}
    hints = ["h"]
    verdict = Verdict(keep=True, scores=scores, hints=hints)
    scores["a"] = 2.0
    hints.append("more")
    assert verdict.scores["a"] == 1.0 and tuple(verdict.hints) == ("h",)


def test_judge_input_is_frozen(tmp_path: Path) -> None:
    item = JudgeInput("A", tmp_path / "A.jpg", "jpeg", [], {})
    with pytest.raises(dataclasses.FrozenInstanceError):
        item.stem = "B"  # type: ignore[misc]


def test_plugin_exports() -> None:
    expected = {
        "Judge",
        "Verdict",
        "JudgeInput",
        "ModelSpec",
        "load_preview",
        "ToolContext",
        "PhotoError",
        "Tool",
        "ImportTool",
        "check_unknown_options",
    }
    assert expected <= set(plugin.__all__)
    for name in plugin.__all__:
        assert hasattr(plugin, name)


def test_context_collects_scores_and_hints() -> None:
    ctx = ToolContext(photo_id="A", logger=logging.getLogger("t"))
    ctx.add_score("sharpness", 3)
    ctx.add_score("sharpness", 4.5)
    ctx.add_hint("first")
    ctx.add_hint("second")
    assert ctx.scores == {"sharpness": 4.5}
    assert ctx.hints == ["first", "second"]


def test_context_rejects_bad_scores() -> None:
    ctx = ToolContext(photo_id="A")
    with pytest.raises(ValueError):
        ctx.add_score("x", float("nan"))
    with pytest.raises(ValueError):
        ctx.add_score("", 1.0)
    with pytest.raises(ValueError):
        ctx.add_hint("")


def test_context_is_backward_compatible() -> None:
    ctx = ToolContext("A", {"k": 1}, "raw", [], logging.getLogger("t"))
    assert ctx.options == {"k": 1} and ctx.scores == {} and ctx.hints == []


def test_registry_accepts_judges_and_lists_type_and_group() -> None:
    registry = make_registry()
    assert isinstance(registry.get("cull", "reject_odd"), RejectOdd)
    infos = {i.name: i for i in registry.all()}
    assert infos["reject_odd"].tool_type == "judge" and infos["reject_odd"].group is False
    assert infos["keep_first"].group is True
    assert infos["fake_a"].tool_type == "tool" and infos["fake_a"].group is False
    assert infos["link"].tool_type == "import"


def test_registry_dedupes_judge_classes() -> None:
    registry = Registry([RejectOdd, RejectOdd, GroupKeepFirst])
    assert [i.name for i in registry.all()] == ["keep_first", "reject_odd"]


def test_tools_command_shows_type_and_group(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["tools"]) == 0
    lines = capsys.readouterr().out.splitlines()
    header = lines[0].split()
    assert "type" in header and "group" in header
    rows = {line.split()[0]: line.split() for line in lines[1:]}
    assert "link" in rows and "import" in rows["link"]
    assert "basic" in rows and "tool" in rows["basic"]


def test_judges_implementing_only_one_method_are_recognised() -> None:
    from nightlab.tools.base import is_judge, tool_type
    from nightlab.tools.judge_blur import BlurJudge
    from nightlab.tools.judge_series import SeriesJudge
    from tests.fakes import StubBasic

    assert is_judge(BlurJudge()) and is_judge(SeriesJudge())
    assert not is_judge(StubBasic())
    assert tool_type(SeriesJudge()) == "judge"
    infos = {i.name: i for i in Registry([BlurJudge, SeriesJudge]).all()}
    assert infos["series"].group is True and infos["blur"].group is False


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_verdict_rejects_non_finite_scores(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        Verdict(keep=True, scores={"x": bad})


def test_report_json_refuses_non_finite_numbers(tmp_path: Path) -> None:
    from nightlab.report import RunReport

    report = RunReport()
    report.scores["P1"] = {"x": float("nan")}
    with pytest.raises(ValueError):
        report.write_json(tmp_path / "report.json")
    assert list(tmp_path.iterdir()) == []


def test_single_and_group_judge_protocols_are_exported() -> None:
    from nightlab.plugin import GroupJudge, Judge, SingleJudge
    from nightlab.tools.judge_blur import BlurJudge
    from nightlab.tools.judge_series import SeriesJudge

    assert isinstance(BlurJudge(), SingleJudge) and not isinstance(BlurJudge(), GroupJudge)
    assert isinstance(SeriesJudge(), GroupJudge) and not isinstance(SeriesJudge(), SingleJudge)
    assert set(Judge.__args__) == {SingleJudge, GroupJudge}  # type: ignore[attr-defined]


def test_judge_whose_group_flag_does_not_match_its_method_is_not_registered() -> None:
    class GroupFlagOnly:
        name = "liar_group"
        steps = frozenset({"cull"})
        accepts = frozenset({"jpeg"})
        group = True

        def validate_options(self, options: dict[str, Any]) -> list[str]:
            return []

        def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
            return Verdict(keep=True)

    class SingleFlagOnly:
        name = "liar_single"
        steps = frozenset({"cull"})
        accepts = frozenset({"jpeg"})
        group = False

        def validate_options(self, options: dict[str, Any]) -> list[str]:
            return []

        def judge_group(self, photos: Any, ctx: ToolContext) -> Any:
            return {}

    registry = Registry([GroupFlagOnly, SingleFlagOnly, RejectOdd])
    assert not registry.has("cull", "liar_group") and not registry.has("cull", "liar_single")
    assert registry.has("cull", "reject_odd")
    assert len(registry.warnings) == 2
    assert any("liar_group" in w and "judge_group" in w for w in registry.warnings)
    assert any("liar_single" in w and "judge()" in w for w in registry.warnings)

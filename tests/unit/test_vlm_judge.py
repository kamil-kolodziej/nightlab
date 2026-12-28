"""The `vlm_judge` single judge (the model's answers are canned)."""

import base64
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from nightlab import vlm
from nightlab.plugin import JudgeInput, ToolContext
from nightlab.tools.vlm_judge import VlmJudge
from nightlab.vlm import VlmSettings, VlmStartError
from tests.unit.test_judge_series import scene, write
from tests.vlm_fakes import FakeServer, FakeTransport, installed, make_runtime


def answer(**changes: Any) -> dict[str, Any]:
    value: dict[str, Any] = {
        "technical": 8,
        "aesthetic": 6,
        "main_face": {"present": True, "eyes_closed": False, "confidence": 0.9, "laughing": False},
        "people": 1,
        "exposure_intent": "ok",
        "issues": ["slightly soft"],
        "keep_recommendation": True,
        "reason": "good moment",
    }
    value.update(changes)
    return value


def closed(
    confidence: float, present: bool = True, laughing: bool = False, people: int = 1
) -> dict[str, Any]:
    face = {
        "present": present,
        "eyes_closed": True,
        "confidence": confidence,
        "laughing": laughing,
    }
    return answer(main_face=face, people=people)


def photo(tmp_path: Path, size: tuple[int, int] = (800, 600), name: str = "P1") -> JudgeInput:
    image = cv2.resize(scene("A"), size)
    path = write(tmp_path / f"{name}.jpg", image)
    return JudgeInput(name, path, "jpeg", [path], {})


def judge(
    photo_input: JudgeInput, answers: list[Any], options: dict[str, Any] | None = None, **kw: Any
) -> tuple[Any, ToolContext, Any, Any]:
    ctx = ToolContext(photo_id=photo_input.stem, options=options or {}, step="cull")
    with installed(answers, **kw) as (_, transport, report):
        verdict = VlmJudge().judge(photo_input, ctx)
    return verdict, ctx, (transport, report)


def test_metadata() -> None:
    tool = VlmJudge()
    assert tool.name == "vlm_judge" and tool.steps == frozenset({"cull"})
    assert tool.accepts == frozenset({"raw", "tiff", "jpeg"}) and tool.group is False
    assert tool.uses_vlm is True


def test_scores_the_photo_and_keeps_it(tmp_path: Path) -> None:
    verdict, ctx, (transport, report) = judge(photo(tmp_path), [answer()])
    assert verdict.keep and dict(verdict.scores) == {
        "vlm_technical": 8.0,
        "vlm_aesthetic": 6.0,
        "vlm_eyes_closed": 0.0,
    }
    assert ctx.applied["rejected"] is None
    assert report.problems == [] and len(transport.payloads) == 1


def test_the_judge_asks_for_no_subject_and_writes_no_note(tmp_path: Path) -> None:
    cache = tmp_path / "vlm-cache"
    _, ctx, (transport, _) = judge(photo(tmp_path), [answer()], cache_dir=cache)
    schema = transport.payloads[0]["response_format"]["json_schema"]["schema"]
    assert "subject" not in schema["properties"] and "subject" not in schema["required"]
    assert "subject" not in ctx.applied["answer"]
    assert not [p for p in cache.iterdir() if p.name.startswith("notes-")]


def test_the_model_is_asked_about_laughing_and_the_number_of_people(tmp_path: Path) -> None:
    _, _, (transport, _) = judge(photo(tmp_path), [answer()])
    schema = transport.payloads[0]["response_format"]["json_schema"]["schema"]
    face = schema["properties"]["main_face"]
    assert face["properties"]["laughing"] == {"type": "boolean"}
    assert "laughing" in face["required"]
    assert schema["properties"]["people"] == {"type": "integer", "minimum": 0, "maximum": 100}
    assert "people" in schema["required"]


def test_one_preview_image_within_the_configured_side_is_sent(tmp_path: Path) -> None:
    source = photo(tmp_path, size=(2000, 1500))
    _, _, (transport, _) = judge(source, [answer()], settings=VlmSettings(preview_side=640))
    parts = transport.payloads[0]["messages"][1]["content"]
    images = [p for p in parts if p["type"] == "image_url"]
    assert len(images) == 1
    data = base64.b64decode(images[0]["image_url"]["url"].split(",", 1)[1])
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert max(decoded.shape[:2]) == 640
    assert transport.payloads[0]["response_format"]["json_schema"]["name"] == "vlm_judge"


def test_request_is_tagged_with_photo_tool_and_step(tmp_path: Path) -> None:
    ctx = ToolContext(photo_id="P1", step="cull")
    runtime, _, _, report = make_runtime(["bad", "bad", "bad"])
    with vlm.use_runtime(runtime):
        VlmJudge().judge(photo(tmp_path), ctx)
    problem = report.problems[0]
    assert (problem.photo, problem.tool, problem.step) == ("P1", "vlm_judge", "cull")


# -------------------------------------------------------------------- rejection
def test_closed_eyes_with_high_confidence_reject_the_photo(tmp_path: Path) -> None:
    verdict, ctx, _ = judge(photo(tmp_path), [closed(0.9)])
    assert not verdict.keep
    assert verdict.reason.startswith("vlm: ") and "eyes" in verdict.reason
    assert "good moment" in verdict.reason
    assert verdict.scores["vlm_eyes_closed"] == pytest.approx(0.9)
    assert ctx.applied["rejected"] == verdict.reason


def test_closed_eyes_below_the_threshold_keep_the_photo(tmp_path: Path) -> None:
    verdict, _, _ = judge(photo(tmp_path), [closed(0.79)])
    assert verdict.keep and verdict.scores["vlm_eyes_closed"] == pytest.approx(0.79)


def test_the_threshold_boundary_is_inclusive(tmp_path: Path) -> None:
    assert not judge(photo(tmp_path), [closed(0.8)])[0].keep


def test_eyes_confidence_option_moves_the_threshold(tmp_path: Path) -> None:
    assert not judge(photo(tmp_path), [closed(0.6)], {"eyes_confidence": 0.5})[0].keep


def test_reject_eyes_can_be_switched_off(tmp_path: Path) -> None:
    verdict, _, _ = judge(photo(tmp_path), [closed(0.99)], {"reject_eyes": False})
    assert verdict.keep and verdict.scores["vlm_eyes_closed"] == pytest.approx(0.99)


def test_eyes_closed_without_a_face_is_ignored(tmp_path: Path) -> None:
    verdict, _, _ = judge(photo(tmp_path), [closed(0.99, present=False)])
    assert verdict.keep and verdict.scores["vlm_eyes_closed"] == 0.0


def test_closed_eyes_of_a_laughing_person_keep_the_photo(tmp_path: Path) -> None:
    verdict, ctx, _ = judge(photo(tmp_path), [closed(0.9, laughing=True)])
    assert verdict.keep and verdict.scores["vlm_eyes_closed"] == pytest.approx(0.9)
    assert ctx.applied["rejected"] is None


def test_closed_eyes_in_a_group_of_three_keep_the_photo(tmp_path: Path) -> None:
    verdict, ctx, _ = judge(photo(tmp_path), [closed(0.9, people=3)])
    assert verdict.keep and verdict.scores["vlm_eyes_closed"] == pytest.approx(0.9)
    assert ctx.applied["rejected"] is None


def test_closed_eyes_with_only_two_people_reject_the_photo(tmp_path: Path) -> None:
    verdict, _, _ = judge(photo(tmp_path), [closed(0.9, people=2)])
    assert not verdict.keep and "eyes closed" in verdict.reason


def test_low_technical_score_does_not_reject_by_default(tmp_path: Path) -> None:
    assert judge(photo(tmp_path), [answer(technical=1)])[0].keep


def test_low_technical_score_rejects_when_configured(tmp_path: Path) -> None:
    options = {"reject_technical_below": 3}
    verdict, _, _ = judge(photo(tmp_path), [answer(technical=2, reason="blurry")], options)
    assert not verdict.keep and verdict.reason.startswith("vlm: ") and "2/10" in verdict.reason
    assert "blurry" in verdict.reason
    assert judge(photo(tmp_path), [answer(technical=4)], options)[0].keep


def test_a_score_equal_to_the_threshold_is_kept(tmp_path: Path) -> None:
    options = {"reject_technical_below": 3}
    assert judge(photo(tmp_path), [answer(technical=3)], options)[0].keep


@pytest.mark.parametrize("excuse", [{"laughing": True}, {"people": 4}])
def test_excused_closed_eyes_do_not_skip_the_technical_check(
    tmp_path: Path, excuse: dict[str, Any]
) -> None:
    options = {"reject_technical_below": 3}
    value = closed(0.9, **excuse) | {"technical": 2}
    verdict, ctx, _ = judge(photo(tmp_path), [value], options)
    assert not verdict.keep and verdict.reason.startswith("vlm: technical quality 2/10")
    assert ctx.applied["rejected"] == verdict.reason


@pytest.mark.parametrize(
    "excuse, hint",
    [
        ({"laughing": True}, "closed eyes kept: the person is laughing"),
        ({"people": 3}, "closed eyes kept: group photo (3 people)"),
    ],
)
def test_a_photo_kept_despite_closed_eyes_gets_a_hint(
    tmp_path: Path, excuse: dict[str, Any], hint: str
) -> None:
    verdict, _, _ = judge(photo(tmp_path), [closed(0.9, **excuse)])
    assert verdict.keep and verdict.hints == (hint,)


@pytest.mark.parametrize("confidence, options", [(0.9, {"reject_eyes": False}), (0.79, {})])
def test_no_hint_when_the_closed_eyes_would_not_reject_anyway(
    tmp_path: Path, confidence: float, options: dict[str, Any]
) -> None:
    value = closed(confidence, laughing=True, people=4)
    verdict, _, _ = judge(photo(tmp_path), [value], options)
    assert verdict.keep and verdict.hints == ()


def test_keep_recommendation_alone_never_rejects(tmp_path: Path) -> None:
    assert judge(photo(tmp_path), [answer(keep_recommendation=False)])[0].keep


# ---------------------------------------------------------------------- failures
def test_a_model_that_cannot_answer_keeps_the_photo_and_is_recorded(tmp_path: Path) -> None:
    verdict, ctx, (transport, report) = judge(photo(tmp_path), ["x", "y", "z"])
    assert verdict.keep and dict(verdict.scores) == {}
    assert len(transport.payloads) == 3
    assert [p.fallback for p in report.problems] == [False, False, True]
    assert report.problems[-1].action == "kept the photo"
    assert ctx.applied == {"answer": None, "rejected": None}


def test_a_retry_that_works_gives_a_normal_verdict(tmp_path: Path) -> None:
    verdict, _, (_, report) = judge(photo(tmp_path), ["x", answer()])
    assert verdict.keep and verdict.scores["vlm_technical"] == 8.0
    assert len(report.problems) == 1 and not report.problems[0].fallback


def test_out_of_range_scores_are_retried(tmp_path: Path) -> None:
    verdict, _, (_, report) = judge(photo(tmp_path), [answer(technical=11), answer()])
    assert verdict.scores["vlm_technical"] == 8.0
    assert report.problems[0].kind == "out_of_range"


def test_a_start_failure_is_not_swallowed(tmp_path: Path) -> None:
    runtime, _, _, _ = make_runtime(
        server=FakeServer(FakeTransport(), fail_start="llama-server missing")
    )
    with vlm.use_runtime(runtime), pytest.raises(VlmStartError):
        VlmJudge().judge(photo(tmp_path), ToolContext(photo_id="P1", step="cull"))


def test_the_second_run_is_served_from_the_cache(tmp_path: Path) -> None:
    cache = tmp_path / "vlm-cache"
    source = photo(tmp_path)
    judge(source, [answer()], cache_dir=cache)
    _, _, (transport, report) = judge(source, [answer()], cache_dir=cache)
    assert transport.payloads == [] and report.cache_hits == 1


# ---------------------------------------------------------------------- options
@pytest.mark.parametrize(
    "options, message",
    [
        ({"nope": 1}, "unknown option 'nope'"),
        ({"reject_eyes": "yes"}, "reject_eyes"),
        ({"eyes_confidence": 1.5}, "eyes_confidence"),
        ({"eyes_confidence": 0}, "eyes_confidence"),
        ({"reject_technical_below": 11}, "reject_technical_below"),
        ({"reject_technical_below": 2.5}, "reject_technical_below"),
        ({"reject_technical_below": True}, "reject_technical_below"),
    ],
)
def test_option_validation(options: dict[str, Any], message: str) -> None:
    assert any(message in e for e in VlmJudge().validate_options(options))


def test_valid_options() -> None:
    options = {"reject_eyes": False, "eyes_confidence": 0.9, "reject_technical_below": 0}
    assert VlmJudge().validate_options(options) == []


def test_a_foreign_script_in_the_reason_is_removed(tmp_path: Path) -> None:
    verdict, ctx, _ = judge(photo(tmp_path), [closed(0.9) | {"reason": "dark in昏 light"}])
    assert "昏" not in verdict.reason and "dark in light" in verdict.reason
    assert ctx.applied["answer"]["reason"] == "dark in light"


def test_foreign_script_in_issues_is_removed_and_empty_items_dropped(tmp_path: Path) -> None:
    _, ctx, _ = judge(photo(tmp_path), [answer(issues=["soft 昏 focus", "昏昏", "noise"])])
    assert ctx.applied["answer"]["issues"] == ["soft focus", "noise"]

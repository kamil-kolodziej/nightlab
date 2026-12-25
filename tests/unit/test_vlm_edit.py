"""The `vlm_edit` tool: the model suggests `adjust` parameters in a loop."""

import base64
import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from nightlab import vlm
from nightlab.tools.adjust import AdjustParams, adjust_image
from nightlab.tools.base import ToolContext
from nightlab.tools.imageio import read_icc_profile, read_image, to_float, write_tiff16
from nightlab.tools.vlm_edit import EDIT_PARAMETERS, SCHEMA, VlmEdit
from nightlab.vlm import VlmSettings
from tests.conftest import make_source_jpeg, srgb_profile_bytes
from tests.vlm_fakes import installed, make_runtime


def params(done: bool = False, rationale: str = "because", **values: float) -> dict[str, Any]:
    base: dict[str, Any] = {name: 0.0 for name in EDIT_PARAMETERS}
    base.update(values)
    return {**base, "done": done, "rationale": rationale}


def make_photo(path: Path, level: int = 20000) -> Path:
    rng = np.random.default_rng(3)
    image = np.clip(level + rng.normal(0, 3000, (60, 80, 3)), 0, 65535).astype(np.uint16)
    write_tiff16(path, image, srgb_profile_bytes())
    return path


@pytest.fixture
def photo(tmp_path: Path) -> Path:
    return make_photo(tmp_path / "A.tif")


def run_tool(
    photo: Path,
    answers: list[Any],
    options: dict[str, Any] | None = None,
    sources: list[Path] | None = None,
    **kw: Any,
) -> tuple[Path, ToolContext, Any, Any]:
    out_dir = photo.parent / "out"
    out_dir.mkdir(exist_ok=True)
    ctx = ToolContext(
        photo_id="A", options=options or {}, step="develop", source_files=sources or []
    )
    with installed(answers, **kw) as (_runtime, transport, report):
        result = VlmEdit().run(photo, out_dir, ctx)
    return result, ctx, transport, report


def sent_image(payload: dict[str, Any]) -> Any:
    parts = payload["messages"][1]["content"]
    url = next(p for p in parts if p["type"] == "image_url")["image_url"]["url"]
    return cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), 1)


def user_text(payload: dict[str, Any]) -> str:
    parts = payload["messages"][1]["content"]
    return str(next(p for p in parts if p["type"] == "text")["text"])


def test_metadata() -> None:
    tool = VlmEdit()
    assert tool.name == "vlm_edit" and tool.steps == frozenset({"develop"})
    assert tool.accepts == frozenset({"tiff", "jpeg"}) and tool.produces is None
    assert tool.uses_vlm is True


@pytest.mark.parametrize(
    "options, message",
    [
        ({"nope": 1}, "unknown option 'nope'"),
        ({"iterations": 0}, "iterations"),
        ({"iterations": 6}, "iterations"),
        ({"iterations": 1.5}, "iterations"),
        ({"max_exposure": 0}, "max_exposure"),
        ({"max_exposure": 2.5}, "max_exposure"),
        ({"max_other": 1.5}, "max_other"),
        ({"max_other": True}, "max_other"),
    ],
)
def test_option_validation(options: dict[str, Any], message: str) -> None:
    assert any(message in e for e in VlmEdit().validate_options(options))


def test_valid_options() -> None:
    assert (
        VlmEdit().validate_options({"iterations": 3, "max_exposure": 1.5, "max_other": 0.3}) == []
    )


# ----------------------------------------------------------------------- the loop
def test_parameters_accumulate_and_are_applied_once_to_the_original(photo: Path) -> None:
    answers = [params(exposure_ev=0.4, contrast=0.1), params(done=True, exposure_ev=0.2)]
    result, ctx, transport, report = run_tool(photo, answers)
    assert len(transport.payloads) == 2 and report.problems == []
    total = AdjustParams(exposure_ev=0.6, contrast=0.1)
    expected = adjust_image(to_float(read_image(photo)), total)
    got = to_float(read_image(result))
    assert np.abs(got - expected).max() < 2e-4
    assert ctx.applied["total"] == {"exposure_ev": pytest.approx(0.6), "contrast": 0.1}
    steps = ctx.applied["iterations"]
    assert [s["iteration"] for s in steps] == [1, 2]
    assert steps[0]["rationale"] == "because" and steps[1]["done"] is True
    assert steps[0]["proposed"] == {"exposure_ev": 0.4, "contrast": 0.1}


def test_the_second_question_shows_the_corrected_image(photo: Path) -> None:
    _, _, transport, _ = run_tool(photo, [params(exposure_ev=0.8), params(done=True)])
    first, second = (sent_image(p).mean() for p in transport.payloads)
    assert second > first + 10  # brighter after +0.8 EV


def test_done_stops_the_loop(photo: Path) -> None:
    _, ctx, transport, _ = run_tool(photo, [params(done=True, exposure_ev=0.3), params()])
    assert len(transport.payloads) == 1 and len(ctx.applied["iterations"]) == 1


def test_iterations_limit_the_questions(photo: Path) -> None:
    _, _, transport, _ = run_tool(photo, [params(exposure_ev=0.1)] * 5)
    assert len(transport.payloads) == 2  # the default
    _, _, transport3, _ = run_tool(photo, [params(exposure_ev=0.1)] * 5, {"iterations": 3})
    assert len(transport3.payloads) == 3


def test_accumulated_values_are_clamped_and_reported(photo: Path) -> None:
    answers = [params(exposure_ev=0.8, saturation=0.5), params(exposure_ev=0.8, saturation=0.5)]
    _, ctx, _, report = run_tool(photo, answers)
    assert ctx.applied["total"] == {"exposure_ev": 1.0, "saturation": 0.6}
    problem = report.problems[-1]
    assert problem.kind == "clamped" and not problem.fallback
    assert "exposure_ev" in problem.detail and (problem.tool, problem.step) == (
        "vlm_edit",
        "develop",
    )


def test_limits_can_be_changed(photo: Path) -> None:
    answers = [params(exposure_ev=1.2), params(done=True)]
    _, ctx, _, report = run_tool(photo, answers, {"max_exposure": 2.0})
    assert ctx.applied["total"] == {"exposure_ev": 1.2} and report.problems == []


def test_opposite_suggestions_cancel_out(photo: Path) -> None:
    result, ctx, _, _ = run_tool(photo, [params(exposure_ev=0.5), params(exposure_ev=-0.5)])
    assert ctx.applied["total"] == {} and result.read_bytes() == photo.read_bytes()


# ---------------------------------------------------------------------- the prompt
def test_prompt_has_exif_and_no_scene_description(tmp_path: Path, photo: Path) -> None:
    source = make_source_jpeg(tmp_path / "A.JPG", iso=3200)
    cache = tmp_path / "vlm-cache"
    cache.mkdir()
    # a subject note left in the cache by an older version must not reach the prompt
    stale = cache / f"notes-{hashlib.sha256(b'A').hexdigest()[:24]}.json"
    stale.write_text('{"photo": "A", "notes": {"subject": "a child on a swing"}}')
    runtime, transport, _, _ = make_runtime([params(done=True)], cache_dir=cache)
    ctx = ToolContext(photo_id="A", step="develop", source_files=[source])
    (tmp_path / "out").mkdir()
    with vlm.use_runtime(runtime):
        VlmEdit().run(photo, tmp_path / "out", ctx)
    text = user_text(transport.payloads[0])
    assert "ISO 3200" in text and "1/250 s" in text and "f/2.8" in text and "30 mm" in text
    assert "a child on a swing" not in text and "Scene" not in text
    assert "none yet" in text.lower()
    assert "TESTCAM" not in text and "Test Lens" not in text  # only the exposure data
    schema = transport.payloads[0]["response_format"]["json_schema"]
    assert schema["name"] == "vlm_edit" and "done" in schema["schema"]["properties"]


def test_later_questions_list_the_corrections_so_far(photo: Path) -> None:
    _, _, transport, _ = run_tool(photo, [params(exposure_ev=0.4), params(done=True)])
    assert "exposure_ev" in user_text(transport.payloads[1])
    assert "0.4" in user_text(transport.payloads[1])


def test_missing_exif_is_fine(photo: Path) -> None:
    _, _, transport, _ = run_tool(photo, [params(done=True)])
    assert "unknown" in user_text(transport.payloads[0]).lower()


def test_preview_side_follows_the_settings(photo: Path) -> None:
    _, _, transport, _ = run_tool(photo, [params(done=True)], settings=VlmSettings(preview_side=40))
    assert max(sent_image(transport.payloads[0]).shape[:2]) == 40


# ------------------------------------------------------------------- failures etc.
def test_a_failing_first_question_leaves_the_photo_unchanged(photo: Path) -> None:
    result, ctx, _, report = run_tool(photo, ["x", "y", "z"])
    assert result.read_bytes() == photo.read_bytes()
    assert report.problems[-1].fallback and ctx.applied["total"] == {}


def test_a_failing_later_question_keeps_what_was_decided_so_far(photo: Path) -> None:
    answers = [params(exposure_ev=0.5), "x", "y", "z"]
    result, ctx, _, report = run_tool(photo, answers)
    assert ctx.applied["total"] == {"exposure_ev": 0.5} and len(ctx.applied["iterations"]) == 1
    assert report.fallbacks("develop") == 1
    assert read_image(result).mean() > read_image(photo).mean()


def test_all_zero_suggestions_leave_the_file_unchanged(photo: Path) -> None:
    result, ctx, _, _ = run_tool(photo, [params(done=True)])
    assert result.read_bytes() == photo.read_bytes() and ctx.applied["total"] == {}


def test_16_bit_and_the_profile_are_kept(photo: Path) -> None:
    result, _, _, _ = run_tool(photo, [params(done=True, exposure_ev=0.3)])
    assert read_image(result).dtype == np.uint16
    assert read_icc_profile(result) == srgb_profile_bytes()
    assert result.parent == photo.parent / "out"


def test_the_answers_are_cached(photo: Path, tmp_path: Path) -> None:
    cache = tmp_path / "vlm-cache"
    run_tool(photo, [params(exposure_ev=0.4), params(done=True)], cache_dir=cache)
    result, _, transport, report = run_tool(photo, ["unused"], cache_dir=cache)
    assert transport.payloads == [] and report.cache_hits == 2
    assert read_image(result).mean() > read_image(photo).mean()


def test_a_foreign_script_in_the_rationale_is_removed(photo: Path) -> None:
    _, ctx, _, _ = run_tool(photo, [params(done=True, rationale="natural 昏 light")])
    assert ctx.applied["iterations"][0]["rationale"] == "natural light"


# -------------------------------------------------------------------- no white balance
WHITE_BALANCE = ("temperature", "tint")


def test_the_schema_and_the_prompt_have_no_white_balance() -> None:
    for name in WHITE_BALANCE:
        assert name not in SCHEMA["properties"] and name not in SCHEMA["required"]
    prompt = vlm.load_prompt("vlm_edit")
    assert prompt.version >= 5
    assert not any(word in prompt.text.lower() for word in WHITE_BALANCE)


def test_the_old_white_balance_limits_are_accepted_but_have_no_effect(photo: Path) -> None:
    options = {"max_temperature": 0.15, "max_tint": 0.15}
    assert VlmEdit().validate_options(options) == []
    result, ctx, _, _ = run_tool(photo, [params(done=True, exposure_ev=0.3)], options)
    assert ctx.applied["total"] == {"exposure_ev": pytest.approx(0.3)}
    assert read_image(result).mean() > read_image(photo).mean()


def test_the_old_white_balance_limits_warn_once_per_run(
    photo: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    runtime, _, _, _ = make_runtime([params(done=True)])
    (tmp_path / "out").mkdir()
    options = {"max_temperature": 0.15, "max_tint": 0.15}
    tool = VlmEdit()  # the registry keeps one instance for the whole run
    with caplog.at_level("WARNING"), vlm.use_runtime(runtime):
        for photo_id in ("A", "B"):
            ctx = ToolContext(photo_id=photo_id, options=options, step="develop")
            tool.run(photo, tmp_path / "out", ctx)
    messages = [r.getMessage() for r in caplog.records if r.name.startswith("nightlab.tool")]
    assert messages == [
        f"vlm_edit: option '{name}' has no effect any more "
        "(the model no longer edits white balance); remove it"
        for name in ("max_temperature", "max_tint")
    ]


def test_without_the_old_options_there_is_no_warning(
    photo: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING"):
        run_tool(photo, [params(done=True)])
    assert not [r for r in caplog.records if r.name.startswith("nightlab.tool")]


def test_other_unknown_options_are_still_errors() -> None:
    errors = VlmEdit().validate_options({"max_blue": 1})
    assert any("unknown option 'max_blue'" in e for e in errors)


def test_an_answer_with_white_balance_is_rejected_and_nothing_is_applied(photo: Path) -> None:
    answer = {n: 0.0 for n in SCHEMA["properties"] if n not in ("done", "rationale")}
    answer.update(done=True, rationale="because", exposure_ev=0.4, temperature=0.3)
    result, ctx, _, report = run_tool(photo, [answer])
    assert result.read_bytes() == photo.read_bytes() and ctx.applied["total"] == {}
    assert report.problems[-1].fallback


def test_applied_edits_never_contain_white_balance(photo: Path) -> None:
    names = [n for n in SCHEMA["properties"] if n not in ("done", "rationale")]
    answer = {**dict.fromkeys(names, 0.1), "done": True, "rationale": "because"}
    _, ctx, _, _ = run_tool(photo, [answer], {"max_other": 1.0})
    assert sorted(ctx.applied["total"]) == sorted(names)
    assert not any(n in ctx.applied["total"] for n in WHITE_BALANCE)
    assert not any(n in ctx.applied["iterations"][0]["proposed"] for n in WHITE_BALANCE)


# ------------------------------------------------------------ taking a correction back
def test_the_prompt_says_a_negative_value_takes_back_an_earlier_correction(photo: Path) -> None:
    _, _, transport, _ = run_tool(photo, [params(exposure_ev=0.4), params(done=True)])
    system = str(transport.payloads[1]["messages"][0]["content"]).lower()
    assert "relative to" in system and "applied so far" in system
    assert "negative" in system and "take back" in system
    assert "exposure_ev 0.4" in user_text(transport.payloads[1])

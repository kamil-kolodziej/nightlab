"""The `vlm_crop` tool: the model proposes a crop and confirms or vetoes the level angle."""

import math
from pathlib import Path
from typing import Any

import pytest

from nightlab.tools.base import ToolContext
from nightlab.tools.crop_level import estimate_tilt
from nightlab.tools.imageio import read_image, write_tiff16
from nightlab.tools.vlm_crop import VlmCrop, final_crop
from tests.unit.test_crop_level import HEIGHT, WIDTH, horizon_scene
from tests.vlm_fakes import installed


def answer(
    left: float = 0.0,
    top: float = 0.0,
    right: float = 0.0,
    bottom: float = 0.0,
    level: str = "none",
    reason: str = "tidier",
) -> dict[str, Any]:
    return {
        "left": left, "top": top, "right": right, "bottom": bottom,
        "level": level, "reason": reason,
    }  # fmt: skip


def photo(tmp_path: Path, tilt: float = 0.0) -> Path:
    path = tmp_path / "in" / "C1.tif"
    path.parent.mkdir(exist_ok=True)
    write_tiff16(path, horizon_scene(tilt))
    return path


def run_tool(
    source: Path, answers: list[Any], options: dict[str, Any] | None = None, **kw: Any
) -> tuple[Path, ToolContext, Any, Any]:
    out_dir = source.parent.parent / "out"
    out_dir.mkdir(exist_ok=True)
    ctx = ToolContext(photo_id="C1", options=options or {}, step="crop")
    with installed(answers, **kw) as (_runtime, transport, report):
        result = VlmCrop().run(source, out_dir, ctx)
    return result, ctx, transport, report


def size(path: Path) -> tuple[int, int]:
    image = read_image(path)
    return image.shape[1], image.shape[0]


def user_text(payload: dict[str, Any]) -> str:
    return str(next(p for p in payload["messages"][1]["content"] if p["type"] == "text")["text"])


# ----------------------------------------------------------------------- metadata
def test_metadata() -> None:
    tool = VlmCrop()
    assert tool.name == "vlm_crop" and tool.steps == frozenset({"crop"})
    assert tool.accepts == frozenset({"tiff", "jpeg"}) and tool.produces is None
    assert tool.uses_vlm is True


@pytest.mark.parametrize(
    "options, message",
    [
        ({"nope": 1}, "unknown option 'nope'"),
        ({"free_aspect": "yes"}, "free_aspect"),
        ({"max_crop": 0}, "max_crop"),
        ({"max_crop": 0.5}, "max_crop"),
        ({"max_crop": True}, "max_crop"),
        ({"max_angle": 20}, "max_angle"),
        ({"min_confidence": 0}, "min_confidence"),
    ],
)
def test_option_validation(options: dict[str, Any], message: str) -> None:
    assert any(message in e for e in VlmCrop().validate_options(options))


def test_valid_options() -> None:
    options = {"free_aspect": True, "max_crop": 0.2, "max_angle": 8, "min_confidence": 0.4}
    assert VlmCrop().validate_options(options) == []


def test_it_is_not_part_of_the_default_pipeline() -> None:
    from nightlab.config import default_config_path

    assert "vlm_" not in default_config_path().read_text()


# ---------------------------------------------------------------- crop constraints
@pytest.mark.parametrize(
    "sides, free, expected",
    [
        ((0.0, 0.0, 0.0, 0.0), True, (0.0, 0.0, 1.0, 1.0)),
        ((0.1, 0.05, 0.1, 0.05), True, (0.1, 0.05, 0.9, 0.95)),
        ((0.1, 0.0, 0.1, 0.0), False, (0.1, 0.1, 0.9, 0.9)),
    ],
)
def test_final_crop_geometry(
    sides: tuple[float, ...], free: bool, expected: tuple[float, ...]
) -> None:
    left, top, right, bottom, _ = final_crop(sides, free, 0.15, 900, 600)
    assert (left, top, right, bottom) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    "sides", [(0.15, 0.15, 0.0, 0.15), (0.3, 0.0, 0.0, 0.0), (0.0, 0.15, 0.15, 0.05), (0.1,) * 4]
)
def test_final_crop_never_exceeds_the_limit_and_keeps_the_aspect(sides: tuple[float, ...]) -> None:
    left, top, right, bottom, _ = final_crop(sides, False, 0.15, 900, 600)
    for removed in (left, top, 1 - right, 1 - bottom):
        assert -1e-9 <= removed <= 0.15 + 1e-9
    assert (right - left) * 900 / ((bottom - top) * 600) == pytest.approx(1.5, rel=1e-6)


def test_final_crop_reports_what_it_clamped() -> None:
    *_, clamped = final_crop((0.3, 0.0, 0.0, 0.0), True, 0.15, 900, 600)
    assert clamped and "left" in clamped[0]
    *_, none = final_crop((0.1, 0.0, 0.0, 0.0), True, 0.15, 900, 600)
    assert none == []


def test_free_aspect_crops_exactly_what_was_asked(tmp_path: Path) -> None:
    result, ctx, _, report = run_tool(
        photo(tmp_path),
        [answer(0.1, 0.05, 0.1, 0.05)],
        {"free_aspect": True},
    )
    assert size(result) == (round(WIDTH * 0.8), round(HEIGHT * 0.9))
    assert report.problems == [] and ctx.applied["crop"]["pixels"] == [90, 30, 810, 570]


def test_by_default_the_aspect_ratio_is_kept(tmp_path: Path) -> None:
    result, _, _, _ = run_tool(photo(tmp_path), [answer(0.1, 0.0, 0.1, 0.0)])
    width, height = size(result)
    assert width / height == pytest.approx(WIDTH / HEIGHT, rel=0.01)
    assert width == pytest.approx(WIDTH * 0.8, abs=2)


def test_more_than_max_crop_is_clamped_and_reported(tmp_path: Path) -> None:
    result, _, _, report = run_tool(photo(tmp_path), [answer(0.3, 0.3, 0.3, 0.3)])
    width, height = size(result)
    assert width >= WIDTH * 0.7 - 2 and height >= HEIGHT * 0.7 - 2
    assert report.problems[0].kind == "clamped" and not report.problems[0].fallback


def test_the_limit_can_be_raised(tmp_path: Path) -> None:
    result, _, _, report = run_tool(
        photo(tmp_path), [answer(0.3, 0.3, 0.3, 0.3)], {"max_crop": 0.3}
    )
    assert size(result)[0] == pytest.approx(WIDTH * 0.4, abs=2) and report.problems == []


def test_sides_beyond_one_half_are_an_invalid_answer(tmp_path: Path) -> None:
    _, _, _, report = run_tool(photo(tmp_path), [answer(0.9), answer()])
    assert report.problems[0].kind == "out_of_range"


def test_no_change_gives_the_same_file(tmp_path: Path) -> None:
    source = photo(tmp_path)
    result, ctx, _, _ = run_tool(source, [answer()])
    assert result.read_bytes() == source.read_bytes() and ctx.applied["crop"] is None


# --------------------------------------------------------------------------- level
def test_a_tilt_the_model_confirms_is_corrected(tmp_path: Path) -> None:
    source = photo(tmp_path, tilt=3.0)
    result, ctx, transport, _ = run_tool(source, [answer(level="confirm")])
    assert len(transport.payloads) == 1 and "3." in user_text(transport.payloads[0])
    image = read_image(result)
    found = estimate_tilt(image, 5.0)
    assert found is None or abs(found[0]) < 0.6
    assert ctx.applied["level"]["decision"] == "confirm" and ctx.applied["level"]["rotated"]
    assert ctx.applied["level"]["detected_degrees"] == pytest.approx(3.0, abs=0.5)
    assert size(result)[0] < WIDTH  # rotating cuts the borders away


def test_a_vetoed_tilt_is_left_alone_and_the_crop_is_asked_again(tmp_path: Path) -> None:
    source = photo(tmp_path, tilt=3.0)
    result, ctx, transport, _ = run_tool(
        source, [answer(level="veto"), answer(0.1, 0.0, 0.1, 0.0, level="none")]
    )
    assert len(transport.payloads) == 2
    assert "no tilt correction" in user_text(transport.payloads[1]).lower()
    assert ctx.applied["level"]["decision"] == "veto" and not ctx.applied["level"]["rotated"]
    found = estimate_tilt(read_image(result), 5.0)
    assert found is not None and found[0] == pytest.approx(3.0, abs=0.6)
    assert size(result)[0] < WIDTH  # the second answer's crop


def test_without_a_detected_tilt_the_model_is_not_asked_about_level(tmp_path: Path) -> None:
    _, ctx, transport, _ = run_tool(photo(tmp_path), [answer(level="confirm")])
    assert "no tilt" in user_text(transport.payloads[0]).lower()
    assert ctx.applied["level"]["decision"] == "none" and not ctx.applied["level"]["rotated"]


def test_a_failing_model_falls_back_to_the_level_alone(tmp_path: Path) -> None:
    source = photo(tmp_path, tilt=3.0)
    result, ctx, _, report = run_tool(source, ["x", "y", "z"])
    assert report.problems[-1].fallback and "level" in report.problems[-1].action
    found = estimate_tilt(read_image(result), 5.0)
    assert found is None or abs(found[0]) < 0.6
    assert ctx.applied["level"]["decision"] == "fallback" and ctx.applied["crop"] is None


def test_a_failing_model_without_tilt_leaves_the_file_alone(tmp_path: Path) -> None:
    source = photo(tmp_path)
    result, _, _, _ = run_tool(source, ["x", "y", "z"])
    assert result.read_bytes() == source.read_bytes()


def test_the_answer_is_cached(tmp_path: Path) -> None:
    source = photo(tmp_path, tilt=3.0)
    cache = tmp_path / "vlm-cache"
    run_tool(source, [answer(level="confirm")], cache_dir=cache)
    _, _, transport, report = run_tool(source, ["unused"], cache_dir=cache)
    assert transport.payloads == [] and report.cache_hits == 1
    assert math.isfinite(report.requests)


def test_a_veto_followed_by_a_failing_second_question_does_nothing_and_says_so(
    tmp_path: Path,
) -> None:
    source = photo(tmp_path, tilt=3.0)
    result, ctx, _, report = run_tool(source, [answer(level="veto"), "x", "y", "z"])
    assert result.read_bytes() == source.read_bytes()
    last = report.problems[-1]
    assert last.fallback and "vetoed" in last.action and "level correction only" not in last.action
    assert ctx.applied["level"]["decision"] == "veto" and not ctx.applied["level"]["rotated"]


def test_level_none_with_a_detected_tilt_counts_as_a_veto(tmp_path: Path) -> None:
    source = photo(tmp_path, tilt=3.0)
    _, ctx, transport, _ = run_tool(source, [answer(level="none"), answer()])
    assert len(transport.payloads) == 2 and ctx.applied["level"]["decision"] == "veto"


def test_a_foreign_script_in_the_reason_is_removed(tmp_path: Path) -> None:
    source = photo(tmp_path)
    _, ctx, _, _ = run_tool(source, [answer(left=0.1, reason="tidier 昏 edge")])
    assert ctx.applied["crop"]["reason"] == "tidier edge"

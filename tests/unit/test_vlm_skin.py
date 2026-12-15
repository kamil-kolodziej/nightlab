"""`vlm_edit` and `vlm_local`: natural skin tones (prompt, limits, skin guard)."""

from pathlib import Path

import numpy as np
import pytest

from nightlab import vlm
from nightlab.tools.imageio import read_image, to_float, write_tiff16
from nightlab.tools.skin import measure, skin_ok
from nightlab.tools.vlm_edit import SCHEMA_VERSION, VlmEdit
from nightlab.tools.vlm_local import VlmLocal
from tests.onnx_fakes import install_detector, yunet_row
from tests.unit.test_skin_guard import FACE, MEDIUM, PALE, face, scene
from tests.unit.test_vlm_edit import make_photo, params, run_tool
from tests.unit.test_vlm_local import answer, edit
from tests.unit.test_vlm_local import run_tool as run_local


# ------------------------------------------------------------------ the new prompt
def test_the_prompt_protects_skin_and_does_not_warm_warm_light() -> None:
    prompt = vlm.load_prompt("vlm_edit")
    text = prompt.text.lower()
    assert prompt.version >= 2 and SCHEMA_VERSION >= 2
    assert "skin" in text and "neutral" in text
    assert "tungsten" in text and "led" in text and "neutralise" in text
    assert "clearly too cold" in text


# ------------------------------------------------------------------------- limits
def test_new_options_are_validated() -> None:
    tool = VlmEdit()
    for key in ("max_temperature", "max_tint"):
        assert tool.validate_options({key: 0.2}) == []
        for bad in (-0.1, 1.5, True, "x"):
            assert any(key in e for e in tool.validate_options({key: bad})), (key, bad)
    assert tool.validate_options({"skin_guard": False}) == []
    assert any("skin_guard" in e for e in tool.validate_options({"skin_guard": 1}))
    assert VlmLocal().validate_options({"skin_guard": True}) == []
    assert any("skin_guard" in e for e in VlmLocal().validate_options({"skin_guard": "no"}))


def test_temperature_and_tint_have_their_own_small_limits(tmp_path: Path) -> None:
    photo = make_photo(tmp_path / "A.tif")
    answers = [
        params(temperature=0.4, tint=0.3, saturation=0.3, exposure_ev=0.5),
        params(done=True, temperature=0.4, tint=0.1),
    ]
    _, ctx, _, report = run_tool(photo, answers, {"skin_guard": False})
    total = ctx.applied["total"]
    assert total["temperature"] == pytest.approx(0.15)  # summed over the rounds, then limited
    assert total["tint"] == pytest.approx(0.15)
    assert total["saturation"] == pytest.approx(0.3) and total["exposure_ev"] == pytest.approx(0.5)
    assert any("temperature" in p.detail and p.kind == "clamped" for p in report.problems)


def test_the_limits_are_independent_from_max_other(tmp_path: Path) -> None:
    photo = make_photo(tmp_path / "A.tif")
    answers = [params(done=True, temperature=0.5, tint=0.5, saturation=0.5)]
    _, ctx, _, _ = run_tool(
        photo,
        answers,
        {"max_other": 0.3, "max_temperature": 0.4, "max_tint": 0.05, "skin_guard": False},
    )
    total = ctx.applied["total"]
    assert total["temperature"] == pytest.approx(0.4)
    assert total["tint"] == pytest.approx(0.05)
    assert total["saturation"] == pytest.approx(0.3)


def test_requirements_include_the_face_model_unless_the_guard_is_off() -> None:
    assert VlmEdit().requirements_for({}) == {"models": ("yunet",)}
    assert VlmEdit().requirements_for({"skin_guard": False}) == {}
    assert VlmLocal().requirements_for({}) == {
        "packages": ("onnxruntime",),
        "models": ("sam21-small", "yunet"),
    }
    assert VlmLocal().requirements_for({"mask": "box"}) == {"models": ("yunet",)}
    assert VlmLocal().requirements_for({"mask": "box", "skin_guard": False}) == {}


# --------------------------------------------------------------------- vlm_edit
def skin_photo(path: Path, rgb: tuple[int, int, int] = PALE) -> Path:
    write_tiff16(path, (scene(rgb) * 65535).astype(np.uint16))
    return path


WARM = {"max_temperature": 1.0, "max_other": 1.0}
RED_LIT = (200, 90, 100)  # a face under red stage light: hue below the natural range


def test_vlm_edit_scales_a_warm_edit_that_would_turn_skin_orange(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_detector(monkeypatch, lambda image: [yunet_row(*FACE)])
    photo = skin_photo(tmp_path / "A.tif")
    result, ctx, _, _ = run_tool(photo, [params(done=True, temperature=0.9, saturation=0.7)], WARM)
    record = ctx.applied["skin_guard"]
    assert record["scaled_temperature_from"] == pytest.approx(0.9) and record["to"] < 0.9
    assert ctx.applied["total"].get("temperature", 0.0) == pytest.approx(record["to"])
    assert any("skin" in hint for hint in ctx.hints)
    before = measure(to_float(read_image(photo)), face())
    after = measure(to_float(read_image(result)), face())
    assert before and after and (skin_ok(before, after) or record["to"] == 0.0)


def test_vlm_edit_without_the_guard_applies_the_proposal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    detector = install_detector(monkeypatch, lambda image: [yunet_row(*FACE)])
    photo = skin_photo(tmp_path / "A.tif")
    _, ctx, _, _ = run_tool(
        photo, [params(done=True, temperature=0.9, saturation=0.7)], {**WARM, "skin_guard": False}
    )
    assert detector.calls == 0 and "skin_guard" not in ctx.applied
    assert ctx.applied["total"]["temperature"] == pytest.approx(0.9)


def test_vlm_edit_keeps_small_edits_and_records_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_detector(monkeypatch, lambda image: [yunet_row(*FACE)])
    photo = skin_photo(tmp_path / "A.tif", MEDIUM)
    _, ctx, _, _ = run_tool(photo, [params(done=True, temperature=0.1, exposure_ev=0.2)])
    assert ctx.applied["total"]["temperature"] == pytest.approx(0.1)
    assert ctx.applied["skin_guard"]["to"] == pytest.approx(0.1) and ctx.hints == []


def test_vlm_edit_without_faces_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_detector(monkeypatch, lambda image: [])
    photo = make_photo(tmp_path / "A.tif")
    _, ctx, _, _ = run_tool(photo, [params(done=True, temperature=0.14)])
    assert ctx.applied["total"]["temperature"] == pytest.approx(0.14)
    assert "skin_guard" not in ctx.applied


def test_the_question_is_not_asked_again_for_the_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_detector(monkeypatch, lambda image: [yunet_row(*FACE)])
    photo = skin_photo(tmp_path / "A.tif")
    _, _, transport, _ = run_tool(photo, [params(done=True, temperature=0.9, saturation=0.7)], WARM)
    assert len(transport.payloads) == 1  # code only, no extra model call


# --------------------------------------------------------------------- vlm_local
def test_vlm_local_scales_edits_that_would_turn_skin_orange(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_detector(monkeypatch, lambda image: [yunet_row(*FACE)])
    photo = skin_photo(tmp_path / "A.tif")
    # the "background" box covers the whole picture, the face included
    edits = answer(edit("background", (0, 0, 1000, 1000), temperature=0.4, saturation=0.4))
    result, ctx, _, _ = run_local(photo, [edits], {"mask": "box", "max_other": 0.4})
    record = ctx.applied["skin_guard"]
    assert record["scaled_temperature_from"] == pytest.approx(0.4) and record["to"] < 0.4
    region = ctx.applied["regions"][0]
    assert region["temperature"] == pytest.approx(record["to"])
    assert any("skin" in hint for hint in ctx.hints)
    before = measure(to_float(read_image(photo)), face())
    after = measure(to_float(read_image(result)), face())
    assert before and after and (skin_ok(before, after) or record["to"] == 0.0)


def test_vlm_local_leaves_edits_away_from_faces_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_detector(monkeypatch, lambda image: [yunet_row(*FACE)])
    photo = skin_photo(tmp_path / "A.tif")
    edits = answer(edit("sky", (0, 0, 1000, 150), temperature=0.4, saturation=0.4))
    _, ctx, _, _ = run_local(photo, [edits], {"mask": "box", "max_other": 0.4})
    assert ctx.applied["regions"][0]["temperature"] == 0.4
    assert ctx.applied["skin_guard"]["to"] == 0.4 and ctx.hints == []


def test_vlm_local_sky_edit_is_kept_next_to_a_red_lit_face(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_detector(monkeypatch, lambda image: [yunet_row(*FACE)])
    photo = skin_photo(tmp_path / "A.tif", RED_LIT)
    edits = answer(edit("sky", (0, 0, 1000, 150), temperature=0.4, saturation=0.4))
    _, ctx, _, _ = run_local(photo, [edits], {"mask": "box", "max_other": 0.4})
    region = ctx.applied["regions"][0]
    assert (region["temperature"], region["saturation"]) == (0.4, 0.4)
    assert ctx.applied["skin_guard"]["to"] == 0.4 and ctx.hints == []


def test_vlm_local_scales_only_the_edits_that_reach_a_face(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_detector(monkeypatch, lambda image: [yunet_row(*FACE)])
    photo = skin_photo(tmp_path / "A.tif")
    edits = answer(
        edit("sky", (0, 0, 1000, 150), temperature=0.4, saturation=0.4),
        edit("faces", (312, 166, 625, 750), saturation=0.4),
    )
    _, ctx, _, _ = run_local(photo, [edits], {"mask": "box", "max_other": 0.4})
    sky, faces = ctx.applied["regions"]
    assert (sky["region"], faces["region"]) == ("sky", "faces")
    assert (sky["temperature"], sky["saturation"]) == (0.4, 0.4)  # far from the face: kept
    assert faces["saturation"] < 0.4  # the face edit alone is scaled
    record = ctx.applied["skin_guard"]
    assert record["scaled_temperature_from"] == 0.4 and record["to"] == 0.4
    assert ctx.hints == [
        f"skin guard: reduced the warming and colour boost of the faces edit to "
        f"{faces['saturation'] / 0.4:.0%} to keep skin tones natural"
    ]


def test_vlm_local_without_the_guard_does_not_look_for_faces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    detector = install_detector(monkeypatch, lambda image: [yunet_row(*FACE)])
    photo = skin_photo(tmp_path / "A.tif")
    edits = answer(edit("background", (0, 0, 1000, 1000), temperature=0.4))
    _, ctx, _, _ = run_local(photo, [edits], {"mask": "box", "skin_guard": False})
    assert detector.calls == 0 and "skin_guard" not in ctx.applied


@pytest.mark.parametrize("rgb", [PALE, MEDIUM, (90, 56, 37)])
def test_vlm_local_judges_only_the_colour_part_of_an_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rgb: tuple[int, int, int]
) -> None:
    install_detector(monkeypatch, lambda image: [yunet_row(*FACE)])
    photo = skin_photo(tmp_path / "A.tif", rgb)
    edits = answer(edit("background", (0, 0, 1000, 1000), exposure_ev=0.7, temperature=0.05))
    _, ctx, _, _ = run_local(photo, [edits], {"mask": "box"})
    assert ctx.applied["skin_guard"]["to"] == 0.05 and ctx.hints == []
    assert ctx.applied["regions"][0]["temperature"] == 0.05


def test_adjust_judges_only_the_colour_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nightlab.tools.adjust import AdjustTool
    from nightlab.tools.base import ToolContext

    install_detector(monkeypatch, lambda image: [yunet_row(*FACE)])
    photo = skin_photo(tmp_path / "A.tif", (90, 56, 37))
    out = tmp_path / "out"
    out.mkdir()
    ctx = ToolContext(
        photo_id="A", options={"exposure_ev": 1.0, "temperature": 0.1, "skin_guard": True}
    )
    AdjustTool().run(photo, out, ctx)
    assert ctx.applied["temperature"] == pytest.approx(0.1) and ctx.hints == []


def test_temperature_and_tint_can_be_switched_off_with_zero(tmp_path: Path) -> None:
    tool = VlmEdit()
    assert tool.validate_options({"max_temperature": 0, "max_tint": 0}) == []
    assert any("max_temperature" in e for e in tool.validate_options({"max_temperature": -0.1}))
    photo = make_photo(tmp_path / "A.tif")
    _, ctx, _, report = run_tool(
        photo,
        [params(done=True, temperature=0.3, tint=0.2, exposure_ev=0.2)],
        {"max_temperature": 0, "max_tint": 0, "skin_guard": False},
    )
    total = ctx.applied["total"]
    assert "temperature" not in total and "tint" not in total
    assert total["exposure_ev"] == pytest.approx(0.2)
    assert not any("-0" in p.detail for p in report.problems)

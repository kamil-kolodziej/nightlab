"""The skin guard: faces are looked at before and after an edit, and an edit that pushes skin
towards orange is scaled back (code only, no model question)."""

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab import faces
from nightlab.skin_settings import SkinSettings
from nightlab.tools import skin
from nightlab.tools.adjust import AdjustParams, AdjustTool, adjust_image
from nightlab.tools.base import ToolContext
from nightlab.tools.imageio import read_image, to_float, write_tiff16
from nightlab.tools.skin import (
    Skin,
    SkinGuard,
    guard_edit,
    is_natural,
    measure,
    plan_correction,
    skin_ok,
    target_skin,
)
from tests.onnx_fakes import install_detector, yunet_row

HEIGHT, WIDTH = 120, 160
FACE = (50.0, 20.0, 50.0, 70.0)  # x, y, w, h of the detected face

#: sRGB colours (RGB 0-255) of a few skin tones
MEDIUM = (198, 134, 66)
PALE = (255, 224, 189)
PINK = (238, 190, 180)
DEEP = (90, 56, 37)
ORANGE = (230, 140, 70)
GREY = (128, 128, 128)
BLUE_HAIR = (30, 40, 190)


def scene(rgb: tuple[int, int, int] = MEDIUM) -> Any:
    """A grey frame with a skin-coloured face area (BGR float32)."""
    image = np.full((HEIGHT, WIDTH, 3), 0.4, dtype=np.float32)
    x, y, w, h = (int(v) for v in FACE)
    image[y : y + h, x : x + w] = np.array(rgb[::-1], dtype=np.float32) / 255.0
    return image


@pytest.fixture
def one_face(monkeypatch: pytest.MonkeyPatch) -> Any:
    return install_detector(monkeypatch, lambda image: [yunet_row(*FACE)])


@pytest.fixture
def no_face(monkeypatch: pytest.MonkeyPatch) -> Any:
    return install_detector(monkeypatch, lambda image: [])


def _colour(region: Any) -> tuple[float, float]:
    """The median hue and chroma of a region (OkLCh)."""
    from nightlab.tools.adjust import _to_oklab
    from nightlab.tools.colour import srgb_decode

    lab = _to_oklab(srgb_decode(region.reshape(-1, 3)[:, ::-1]))
    a, b = float(np.median(lab[:, 1])), float(np.median(lab[:, 2]))
    return math.degrees(math.atan2(b, a)) % 360.0, math.hypot(a, b)


def face() -> faces.Face:
    x, y, w, h = FACE
    return faces.Face(x, y, w, h, 0.9, ())


# -------------------------------------------------------------------- measuring
def test_skin_is_measured_as_hue_angle_and_chroma_in_oklch() -> None:
    medium = measure(scene(MEDIUM), face())
    assert medium is not None
    assert medium.hue == pytest.approx(65.2, abs=0.5) and medium.chroma == pytest.approx(
        0.115, abs=0.003
    )
    pink = measure(scene(PINK), face())
    assert pink is not None and pink.hue < 40 and pink.chroma < 0.07


def test_measuring_ignores_a_few_odd_pixels() -> None:
    image = scene(MEDIUM)
    image[50:56, 70:76] = (0.0, 0.0, 1.0)  # a red spot inside the face area
    odd = measure(image, face())
    plain = measure(scene(MEDIUM), face())
    assert odd is not None and plain is not None
    assert odd.hue == pytest.approx(plain.hue, abs=0.3)
    assert odd.chroma == pytest.approx(plain.chroma, abs=0.003)


def test_a_face_without_skin_like_pixels_is_not_measured() -> None:
    assert measure(np.full((HEIGHT, WIDTH, 3), 0.4, dtype=np.float32), face()) is None  # grey
    blue = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    blue[..., 0] = 0.9
    assert measure(blue, face()) is None


def test_a_face_that_is_mostly_outside_the_image_is_not_measured() -> None:
    outside = faces.Face(WIDTH - 2, HEIGHT - 2, 40, 40, 0.9, ())
    assert measure(scene(), outside) is None


# ----------------------------------------------------------------------- the rule
def test_natural_skin_stays_natural() -> None:
    before = Skin(65.0, 0.10)
    assert skin_ok(before, Skin(63.0, 0.108))
    assert skin_ok(before, Skin(64.0, 0.09))  # less colour is fine
    assert skin_ok(Skin(30.0, 0.06), Skin(33.0, 0.065))


def test_a_move_towards_orange_is_limited() -> None:
    before = Skin(65.0, 0.10)
    assert not skin_ok(before, Skin(65.0, 0.125))  # chroma +0.025
    assert not skin_ok(Skin(30.0, 0.06), Skin(40.0, 0.062))  # pink pulled 10 degrees to orange
    assert skin_ok(Skin(75.0, 0.10), Skin(68.0, 0.101))  # a yellow cast corrected


def test_skin_outside_the_natural_range_is_refused() -> None:
    assert not skin_ok(Skin(60.0, 0.12), Skin(58.0, 0.14))  # too colourful
    assert not skin_ok(Skin(60.0, 0.10), Skin(100.0, 0.10))  # hue far out of range


def test_skin_that_was_already_odd_may_not_get_worse() -> None:
    odd = Skin(58.0, 0.145)  # lit by warm light
    assert skin_ok(odd, Skin(58.5, 0.146))  # nothing changes
    assert skin_ok(odd, Skin(60.0, 0.12))  # neutralised
    assert not skin_ok(odd, Skin(57.0, 0.16))  # warmer still


def test_a_correction_from_a_yellow_cast_is_allowed() -> None:
    before = Skin(75.0, 0.10)
    assert skin_ok(before, Skin(60.0, 0.098))  # 15 degrees towards orange, still natural
    assert not skin_ok(Skin(50.0, 0.10), Skin(57.0, 0.10))  # a rosy skin pushed to orange
    assert not skin_ok(Skin(75.0, 0.10), Skin(60.0, 0.14))  # out of the natural range


# --------------------------------------------------------------- the natural range
def test_the_ceiling_is_lower_near_orange_than_away_from_it() -> None:
    settings = SkinSettings()
    assert settings.ceiling(57.0) < settings.ceiling(20.0) == settings.ceiling(80.0)
    # a natural skin tone (chroma 0.115 at hue 65) stays natural
    assert skin_ok(Skin(65.0, 0.115), Skin(65.0, 0.115), settings)


def test_orange_skin_is_outside_the_natural_range() -> None:
    orange = measure(scene(ORANGE), face())
    assert orange is not None
    assert not is_natural(orange)  # it is orange, not a skin tone
    assert target_skin(orange, SkinSettings()).chroma < orange.chroma


def test_the_thresholds_can_be_changed() -> None:
    strict = SkinSettings(chroma_max=0.10)
    assert not is_natural(Skin(60.0, 0.12), strict)
    assert is_natural(Skin(60.0, 0.12), SkinSettings(chroma_max=0.2))
    # the ceiling follows the chroma limit
    assert strict.ceiling(57.0) < 0.10


# -------------------------------------------------------------------- the guard
def test_no_faces_means_no_guard(no_face: Any) -> None:
    assert SkinGuard.for_image(scene()) is None
    assert no_face.calls == 1


def test_a_missing_model_means_no_guard() -> None:
    assert SkinGuard.for_image(scene()) is None  # the model is not installed in the tests


def test_a_missing_model_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the face model the guard does nothing - the owner must know that."""
    monkeypatch.setattr(faces, "require_model", _missing_model)
    ctx = ToolContext(photo_id="P")
    params = AdjustParams(temperature=1.0)
    final, _ = guard_edit(scene(), params, ctx)
    assert final == params  # the edit goes through unchanged
    assert ctx.applied["skin_guard"]["unavailable"]
    assert any("face model" in hint for hint in ctx.hints)


def _missing_model(name: str) -> Path:
    raise faces.ModelError(f"no model {name}")


def test_tiny_faces_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    install_detector(monkeypatch, lambda image: [yunet_row(10, 10, 3, 3)])
    assert SkinGuard.for_image(scene()) is None


def test_large_images_are_examined_at_a_reduced_size(monkeypatch: pytest.MonkeyPatch) -> None:
    sizes = []

    def rows(image: Any) -> list[list[float]]:
        sizes.append(image.shape[:2])
        return [yunet_row(100, 50, 200, 250)]

    install_detector(monkeypatch, rows)
    big = np.full((1500, 2000, 3), 0.4, dtype=np.float32)
    big[100:600, 200:700] = np.array(MEDIUM[::-1], dtype=np.float32) / 255.0
    guard = SkinGuard.for_image(big)
    assert guard is not None and max(guard.small.shape[:2]) <= 1024
    assert sizes and max(sizes[0]) <= 1024


def test_a_harmless_edit_keeps_its_strength(one_face: Any) -> None:
    guard = SkinGuard.for_image(scene())
    assert guard is not None
    params = AdjustParams(temperature=0.1, saturation=0.05)
    result = guard.choose(lambda s: adjust_image(guard.small, skin.scaled(params, s)))
    assert result.scale == 1.0 and result.faces == 1
    assert result.before and result.after


def test_an_edit_that_makes_skin_orange_is_scaled_down_until_it_is_natural(
    one_face: Any,
) -> None:
    guard = SkinGuard.for_image(scene(PALE))
    assert guard is not None
    params = AdjustParams(temperature=1.0, saturation=0.8, vibrance=0.5, exposure_ev=0.2)
    result = guard.choose(lambda s: adjust_image(guard.small, skin.scaled(params, s)))
    assert 0.0 <= result.scale < 1.0
    # what the guard settled on is acceptable, or can be repaired by a correction of the skin
    final = adjust_image(guard.small, skin.scaled(params, result.scale))
    after = measure(final, face())
    assert after is not None
    assert skin_ok(result.baseline[0], after) or plan_correction(after, result.target[0])[2]
    # and the next step up is neither acceptable nor repairable by a correction
    higher = [s for s in skin.SCALES if s > result.scale]
    if higher:
        step = min(higher)
        above = measure(adjust_image(guard.small, skin.scaled(params, step)), face())
        assert above is not None
        assert not skin_ok(result.baseline[0], above)
        assert not plan_correction(above, result.target[0])[2]


def test_scaling_leaves_the_other_controls_alone() -> None:
    params = AdjustParams(
        temperature=0.8, tint=0.3, saturation=0.4, vibrance=0.2, exposure_ev=0.5, contrast=0.2
    )
    half = skin.scaled(params, 0.5)
    assert (half.temperature, half.saturation, half.vibrance) == (0.4, 0.2, 0.1)
    assert (half.exposure_ev, half.contrast) == (0.5, 0.2)


def test_the_tint_is_scaled_with_the_other_colour_controls() -> None:
    params = AdjustParams(temperature=0.8, tint=0.3, saturation=0.4)
    half = skin.scaled(params, 0.5)
    assert half.tint == pytest.approx(0.15)


def test_cooling_is_never_scaled(one_face: Any) -> None:
    guard = SkinGuard.for_image(scene(ORANGE))
    assert guard is not None
    params = AdjustParams(temperature=-0.8)
    result = guard.choose(lambda s: adjust_image(guard.small, skin.scaled(params, s)))
    assert result.scale == 1.0


def test_the_record_has_before_after_and_the_scaled_temperature(one_face: Any) -> None:
    params = AdjustParams(temperature=1.0, saturation=0.8)
    ctx = ToolContext(photo_id="P")
    final, _ = guard_edit(scene(PALE), params, ctx)
    record = ctx.applied["skin_guard"]
    assert record["faces"] == 1
    assert set(record["before"][0]) == {"hue", "chroma"} and set(record["after"][0]) == {
        "hue",
        "chroma",
    }
    assert record["scaled_temperature_from"] == 1.0
    assert record["to"] == pytest.approx(final.temperature)
    assert final.temperature < 1.0
    assert any("skin" in hint for hint in ctx.hints)


def test_the_record_holds_the_thresholds_that_were_in_force(one_face: Any) -> None:
    ctx = ToolContext(photo_id="P")
    guard_edit(scene(MEDIUM), AdjustParams(temperature=0.1), ctx)
    settings = ctx.applied["skin_guard"]["settings"]
    assert settings["hue_min"] == 20.0 and settings["chroma_max"] == 0.13
    assert settings["correct"] is True


def test_without_faces_nothing_is_recorded_or_changed(no_face: Any) -> None:
    ctx = ToolContext(photo_id="P")
    params = AdjustParams(temperature=1.0)
    final, _ = guard_edit(scene(), params, ctx)
    assert final == params
    assert "skin_guard" not in ctx.applied and ctx.hints == []


def test_a_harmless_edit_is_recorded_without_a_hint(one_face: Any) -> None:
    ctx = ToolContext(photo_id="P")
    params = AdjustParams(temperature=0.05)
    final, _ = guard_edit(scene(), params, ctx)
    assert final == params
    assert ctx.applied["skin_guard"]["scaled_temperature_from"] == 0.05
    assert ctx.applied["skin_guard"]["to"] == 0.05 and ctx.hints == []


def test_edits_without_colour_changes_still_correct_the_skin(one_face: Any) -> None:
    ctx = ToolContext(photo_id="P")
    params = AdjustParams(exposure_ev=0.5)
    final, _ = guard_edit(scene(ORANGE), params, ctx)
    assert final.exposure_ev == 0.5
    assert ctx.applied["skin_guard"]["faces"] == 1


# --------------------------------------------------------------- the correction
def test_skin_that_is_too_orange_is_pulled_back_into_the_natural_range(one_face: Any) -> None:
    ctx = ToolContext(photo_id="P")
    _, image = guard_edit(scene(ORANGE), AdjustParams(exposure_ev=0.2), ctx)
    after = measure(image, face())
    assert after is not None
    assert after.chroma < 0.1383  # less colourful than before
    assert after.hue == pytest.approx(56.0, abs=1.0)  # the hue stays where it was
    corrections = ctx.applied["skin_guard"]["corrections"]
    assert corrections and corrections[0]["complete"] is True
    assert any("natural range" in hint for hint in ctx.hints)


def test_a_corrected_skin_is_natural(one_face: Any) -> None:
    ctx = ToolContext(photo_id="P")
    _, image = guard_edit(scene(ORANGE), AdjustParams(exposure_ev=0.2), ctx)
    after = measure(image, face())
    assert after is not None
    assert skin_ok(Skin(56.0, 0.1158), after)


def test_a_natural_skin_is_not_touched(one_face: Any) -> None:
    ctx = ToolContext(photo_id="P")
    _, image = guard_edit(scene(MEDIUM), AdjustParams(exposure_ev=0.2), ctx)
    after = measure(image, face())
    record = ctx.applied["skin_guard"]
    baseline = Skin(**record["baseline"][0])
    assert after is not None
    # the skin is as it is after the exposure: the guard did not touch it
    assert after.hue == pytest.approx(baseline.hue, abs=0.2)
    assert after.chroma == pytest.approx(baseline.chroma, abs=0.002)
    assert record["corrections"] == []


def test_the_correction_does_not_touch_a_colour_that_is_not_skin(one_face: Any) -> None:
    """Hair of another colour inside the face box keeps its colour."""
    image = scene(ORANGE)
    x, y, w, h = (int(v) for v in FACE)
    hair = (slice(y, y + h // 3), slice(x, x + w))
    image[hair] = np.array(BLUE_HAIR[::-1], dtype=np.float32) / 255.0
    ctx = ToolContext(photo_id="P")
    _, final = guard_edit(image, AdjustParams(exposure_ev=0.2), ctx)
    before = _colour(image[hair])
    after = _colour(final[hair])
    assert after[0] == pytest.approx(before[0], abs=2.0)  # the hue did not move
    assert after[1] == pytest.approx(before[1], rel=0.08)  # the chroma did not drop


def test_the_correction_never_adds_colour(one_face: Any) -> None:
    ctx = ToolContext(photo_id="P")
    _, image = guard_edit(scene(GREY), AdjustParams(temperature=0.5), ctx)
    assert np.abs(image - scene(GREY)).max() < 1e-6  # a grey face stays grey


def test_a_black_and_white_photo_gets_no_colour(one_face: Any) -> None:
    ctx = ToolContext(photo_id="P")
    params = AdjustParams(temperature=0.5, saturation=0.4)
    final, image = guard_edit(scene(GREY), params, ctx)
    assert final.temperature == 0.0 and final.saturation == 0.0
    assert np.abs(image - scene(GREY)).max() < 1e-6
    assert any("no colour" in hint for hint in ctx.hints)


def test_the_correction_is_bounded(one_face: Any) -> None:
    """A skin that is far off is corrected as far as the settings allow, no further."""
    settings = SkinSettings(max_correct_chroma=0.01, max_correct_hue=2.0)
    after = Skin(56.0, 0.20)
    target = Skin(56.0, 0.1158)
    hue_delta, factor, complete = plan_correction(after, target, settings)
    assert hue_delta == pytest.approx(0.0)
    assert factor == pytest.approx((0.20 - 0.01) / 0.20)
    assert complete is False


def test_the_correction_can_be_switched_off(one_face: Any) -> None:
    ctx = ToolContext(photo_id="P", skin=SkinSettings(correct=False))
    _, image = guard_edit(scene(ORANGE), AdjustParams(exposure_ev=0.2), ctx)
    after = measure(image, face())
    assert after is not None and after.chroma == pytest.approx(0.1449, abs=0.002)
    assert ctx.applied["skin_guard"]["corrections"] == []


# ----------------------------------------------------------------------- `adjust`
def photo_file(path: Path) -> Path:
    write_tiff16(path, (scene(PALE) * 65535).astype(np.uint16))
    return path


def run_adjust(tmp_path: Path, options: dict[str, Any]) -> tuple[Path, ToolContext]:
    photo = photo_file(tmp_path / "A.tif")
    out = tmp_path / "out"
    out.mkdir()
    ctx = ToolContext(photo_id="A", options=options, step="style")
    return AdjustTool().run(photo, out, ctx), ctx


def test_adjust_does_not_guard_by_default(tmp_path: Path, one_face: Any) -> None:
    result, ctx = run_adjust(tmp_path, {"temperature": 1.0, "saturation": 0.8})
    assert one_face.calls == 0 and "skin_guard" not in ctx.applied
    expected = adjust_image(
        to_float(read_image(tmp_path / "A.tif")), AdjustParams(temperature=1.0, saturation=0.8)
    )
    assert np.abs(to_float(read_image(result)) - expected).max() < 2e-4


def test_adjust_can_guard_skin(tmp_path: Path, one_face: Any) -> None:
    _, ctx = run_adjust(tmp_path, {"temperature": 1.0, "saturation": 0.8, "skin_guard": True})
    assert ctx.applied["skin_guard"]["scaled_temperature_from"] == 1.0
    assert ctx.applied.get("temperature", 0.0) < 1.0  # a zero is not listed


def test_adjust_validates_and_declares_the_skin_guard() -> None:
    tool = AdjustTool()
    assert tool.validate_options({"skin_guard": True}) == []
    assert any("skin_guard" in e for e in tool.validate_options({"skin_guard": "yes"}))
    assert tool.requirements_for({}) == {}
    assert tool.requirements_for({"skin_guard": True}) == {"models": ("yunet",)}


# ------------------------------------------------- only the colour edits are judged
TONES = [("pale", PALE), ("medium", MEDIUM), ("deep", DEEP)]


@pytest.mark.parametrize("name, rgb", TONES)
@pytest.mark.parametrize(
    "kw",
    [
        {"exposure_ev": 1.0},
        {"exposure_ev": -1.0},
        {"contrast": 0.6},
        {"shadows": 0.8, "highlights": -0.5},
        {"exposure_ev": 0.7, "contrast": 0.4, "blacks": 0.3},
    ],
)
def test_tone_edits_alone_are_never_scaled(one_face: Any, name: str, rgb: Any, kw: Any) -> None:
    ctx = ToolContext(photo_id="P")
    params = AdjustParams(**kw)
    # no colour control is set, so there is nothing to scale back
    final, _ = guard_edit(scene(rgb), params, ctx)
    assert final == params
    # and with a small colour edit on top the tone edit must not make the guard strict
    with_colour = AdjustParams(**kw, temperature=0.1)
    final, _ = guard_edit(scene(rgb), with_colour, ctx)
    assert final.temperature == 0.1


@pytest.mark.parametrize("name, rgb", TONES)
def test_warming_is_still_scaled_next_to_an_exposure_edit(
    one_face: Any, name: str, rgb: Any
) -> None:
    ctx = ToolContext(photo_id="P")
    params = AdjustParams(temperature=1.0, saturation=0.8, exposure_ev=0.7)
    final, _ = guard_edit(scene(rgb), params, ctx)
    assert final.temperature < 1.0 and final.exposure_ev == 0.7


def test_the_record_keeps_the_original_and_the_baseline(one_face: Any) -> None:
    ctx = ToolContext(photo_id="P")
    guard_edit(scene(MEDIUM), AdjustParams(exposure_ev=1.0, temperature=0.1), ctx)
    record = ctx.applied["skin_guard"]
    assert set(record) >= {"before", "baseline", "after", "target"}


def test_a_face_that_cannot_be_measured_after_the_edit_fails_that_scale(one_face: Any) -> None:
    guard = SkinGuard.for_image(scene(MEDIUM))
    assert guard is not None
    grey = np.full_like(guard.small, 0.4)

    def render(scale: float) -> Any:
        return guard.small if scale <= 0.5 else grey  # the skin is gone at the strong scales

    assert guard.choose(render).scale == 0.5

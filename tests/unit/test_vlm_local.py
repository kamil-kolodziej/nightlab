"""The `vlm_local` tool: region edits proposed by the model, masks by SAM or soft boxes."""

import base64
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from nightlab.tools.base import ToolContext
from nightlab.tools.colour import srgb_decode
from nightlab.tools.imageio import read_image, write_tiff16
from nightlab.tools.vlm_local import FEATHER, VlmLocal, box_mask
from nightlab.vlm import VlmSettings
from tests.onnx_fakes import install_sessions
from tests.sam_fakes import FakeDecoder, FakeEncoder
from tests.vlm_fakes import installed

HEIGHT, WIDTH = 150, 200


def edit(region: str = "sky", box: Any = (0.0, 0.0, 1.0, 0.5), **actions: float) -> dict[str, Any]:
    values = {"exposure_ev": 0.0, "contrast": 0.0, "saturation": 0.0, "temperature": 0.0}
    values.update(actions)
    return {"region": region, "box": list(box), "reason": "because", **values}


def answer(*edits: dict[str, Any]) -> dict[str, Any]:
    return {"edits": list(edits)}


def make_image(path: Path) -> Path:
    image = np.empty((HEIGHT, WIDTH, 3), dtype=np.float32)
    image[: HEIGHT // 2] = (0.8, 0.6, 0.4)  # sky (BGR)
    image[HEIGHT // 2 :] = (0.3, 0.4, 0.3)  # ground
    write_tiff16(path, (image * 65535).astype(np.uint16))
    return path


@pytest.fixture
def photo(tmp_path: Path) -> Path:
    return make_image(tmp_path / "A.tif")


@pytest.fixture
def sam(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeEncoder, FakeDecoder]:
    encoder, decoder = FakeEncoder(), FakeDecoder()
    install_sessions(
        monkeypatch, {"sam21-small/encoder.onnx": encoder, "sam21-small/decoder.onnx": decoder}
    )
    return encoder, decoder


def run_tool(
    photo: Path,
    answers: list[Any],
    options: dict[str, Any] | None = None,
    **kw: Any,
) -> tuple[Path, ToolContext, Any, Any]:
    out_dir = photo.parent / "out"
    out_dir.mkdir(exist_ok=True)
    ctx = ToolContext(photo_id="A", options=options or {}, step="local")
    with installed(answers, **kw) as (_runtime, transport, report):
        result = VlmLocal().run(photo, out_dir, ctx)
    return result, ctx, transport, report


def linear(path: Path) -> Any:
    return srgb_decode(read_image(path).astype(np.float32) / 65535.0)


# ---------------------------------------------------------------------- metadata
def test_metadata_and_requirements() -> None:
    tool = VlmLocal()
    assert tool.name == "vlm_local" and tool.steps == frozenset({"local"})
    assert tool.accepts == frozenset({"tiff", "jpeg"}) and tool.produces is None
    assert tool.uses_vlm is True
    assert tool.requirements_for({}) == {
        "packages": ("onnxruntime",),
        "models": ("sam21-small", "yunet"),  # the face model is for the skin guard
    }
    assert tool.requirements_for({"mask": "sam"}) == tool.requirements_for({})
    assert tool.requirements_for({"mask": "box"}) == {"models": ("yunet",)}
    assert tool.requirements_for({"mask": "box", "skin_guard": False}) == {}


@pytest.mark.parametrize(
    "options, message",
    [
        ({"nope": 1}, "unknown option 'nope'"),
        ({"max_regions": 0}, "max_regions"),
        ({"max_regions": 7}, "max_regions"),
        ({"max_regions": 2.5}, "max_regions"),
        ({"mask": "magic"}, "mask must be"),
        ({"max_exposure": -1}, "max_exposure"),
        ({"max_exposure": 3}, "max_exposure"),
        ({"max_other": 2}, "max_other"),
        ({"max_other": True}, "max_other"),
    ],
)
def test_option_validation(options: dict[str, Any], message: str) -> None:
    assert any(message in e for e in VlmLocal().validate_options(options))


def test_valid_options() -> None:
    options = {"max_regions": 2, "mask": "box", "max_exposure": 1.0, "max_other": 0.2}
    assert VlmLocal().validate_options(options) == []


# ----------------------------------------------------------------------- the edits
def test_a_sky_edit_with_a_sam_mask_changes_only_the_sky(
    photo: Path, sam: tuple[FakeEncoder, FakeDecoder]
) -> None:
    result, ctx, _, report = run_tool(photo, [answer(edit(exposure_ev=-0.5))])
    before, after = linear(photo), linear(result)
    ratio = after[20, 100] / before[20, 100]
    assert ratio == pytest.approx(2**-0.5, abs=0.04)
    assert np.array_equal(read_image(result)[110:], read_image(photo)[110:])
    region = ctx.applied["regions"][0]
    assert region["region"] == "sky" and region["mask"] == "sam" and region["exposure_ev"] == -0.5
    assert region["box"] == [0.0, 0.0, 1.0, 0.5] and region["reason"] == "because"
    assert report.problems == []
    assert result.parent == photo.parent / "out"


def test_the_report_gives_the_share_of_the_image_a_sam_mask_covers(
    photo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the SAM mask is the middle quarter of the sky box (an eighth of the image), not the box
    install_sessions(
        monkeypatch,
        {
            "sam21-small/encoder.onnx": FakeEncoder(),
            "sam21-small/decoder.onnx": FakeDecoder(scale=0.5),
        },
    )
    _, ctx, _, _ = run_tool(photo, [answer(edit(exposure_ev=-0.5))])
    region = ctx.applied["regions"][0]
    assert region["mask"] == "sam"
    assert region["coverage"] == pytest.approx(0.125, abs=0.03)
    assert "sam_coverage" not in region


def test_the_box_mask_needs_no_models(photo: Path) -> None:
    result, ctx, _, _ = run_tool(photo, [answer(edit(exposure_ev=-0.5))], {"mask": "box"})
    ratio = linear(result)[20, 100] / linear(photo)[20, 100]
    assert ratio == pytest.approx(2**-0.5, abs=0.04)
    assert ctx.applied["regions"][0]["mask"] == "box"
    assert np.array_equal(read_image(result)[120:], read_image(photo)[120:])


def test_the_report_gives_the_coverage_of_box_and_inverse_masks(photo: Path) -> None:
    edits = answer(
        edit("sky", (0, 0, 1, 0.5), saturation=0.2),
        edit("main_subject", (0.0, 0.5, 1.0, 1.0), saturation=0.2),
        edit("background", (0, 0, 1, 1), exposure_ev=-0.5),
    )
    _, ctx, _, _ = run_tool(photo, [edits], {"mask": "box"})
    sky, subject, background = ctx.applied["regions"]
    assert sky["coverage"] == pytest.approx(0.5, abs=0.05)
    assert 0.2 < subject["coverage"] < 0.5  # an ellipse inside the lower half
    assert background["mask"] == "inverse of the subject masks"
    assert 0.5 < background["coverage"] < 0.8
    assert all("sam_coverage" not in r for r in (sky, subject, background))


def test_two_edits_apply_one_after_the_other(photo: Path) -> None:
    edits = answer(
        edit("sky", (0, 0, 1, 0.5), exposure_ev=-0.3),
        edit("background", (0, 0.5, 1, 1), exposure_ev=0.3),
    )
    result, ctx, _, _ = run_tool(photo, [edits], {"mask": "box"})
    after, before = linear(result), linear(photo)
    assert after[20, 100, 0] < before[20, 100, 0] and after[130, 100, 0] > before[130, 100, 0]
    assert [r["region"] for r in ctx.applied["regions"]] == ["sky", "background"]


def test_background_is_everything_but_the_subject(photo: Path) -> None:
    edits = answer(
        edit("main_subject", (0.35, 0.3, 0.65, 0.8), saturation=0.2),
        edit("background", (0, 0, 1, 1), exposure_ev=-0.5),
    )
    result, _, _, _ = run_tool(photo, [edits], {"mask": "box"})
    before, after = linear(photo), linear(result)
    outside = after[10, 10] / before[10, 10]
    inside = after[60, 100] / before[60, 100]
    assert outside[0] == pytest.approx(2**-0.5, abs=0.05)
    assert inside[0] > 0.9  # the subject keeps (nearly) its brightness


def test_actions_beyond_the_limits_are_clamped_and_recorded(photo: Path) -> None:
    result, ctx, _, report = run_tool(
        photo, [answer(edit(exposure_ev=-1.4, saturation=0.9))], {"mask": "box"}
    )
    region = ctx.applied["regions"][0]
    assert region["exposure_ev"] == -0.7 and region["saturation"] == 0.4
    problem = report.problems[0]
    assert problem.kind == "clamped" and not problem.fallback
    assert (problem.tool, problem.step, problem.photo) == ("vlm_local", "local", "A")
    assert "exposure_ev" in problem.detail and "saturation" in problem.detail
    assert linear(result)[20, 100, 0] < linear(photo)[20, 100, 0]


def test_the_exposure_limit_is_what_is_applied(photo: Path) -> None:
    result, _, _, _ = run_tool(photo, [answer(edit(exposure_ev=-1.4))], {"mask": "box"})
    ratio = linear(result)[20, 100, 0] / linear(photo)[20, 100, 0]
    assert ratio == pytest.approx(2**-0.7, abs=0.04)


def test_limits_can_be_raised(photo: Path) -> None:
    _, ctx, _, report = run_tool(
        photo, [answer(edit(exposure_ev=-1.4))], {"mask": "box", "max_exposure": 1.5}
    )
    assert ctx.applied["regions"][0]["exposure_ev"] == -1.4 and report.problems == []


def test_more_regions_than_allowed_is_an_invalid_answer(photo: Path) -> None:
    too_many = answer(*[edit(exposure_ev=-0.1) for _ in range(4)])
    _, ctx, _, report = run_tool(
        photo, [too_many, answer(edit(exposure_ev=-0.1))], {"mask": "box", "max_regions": 3}
    )
    assert report.problems[0].kind == "out_of_range" and len(ctx.applied["regions"]) == 1


def test_unknown_regions_are_rejected_and_the_question_is_retried(photo: Path) -> None:
    _, ctx, transport, report = run_tool(
        photo, [answer(edit("ceiling", exposure_ev=-0.5)), answer(edit(exposure_ev=-0.5))],
        {"mask": "box"},
    )  # fmt: skip
    assert len(transport.payloads) == 2 and report.problems[0].kind == "out_of_range"
    assert ctx.applied["regions"][0]["region"] == "sky"


def test_boxes_must_have_a_positive_size(photo: Path) -> None:
    bad = answer(edit(box=(0.6, 0.2, 0.4, 0.8), exposure_ev=-0.5))
    _, _, _, report = run_tool(photo, [bad, answer(edit(exposure_ev=-0.5))], {"mask": "box"})
    assert report.problems and "box" in report.problems[0].detail


def test_no_edits_leave_the_file_unchanged(photo: Path) -> None:
    result, ctx, _, report = run_tool(photo, [answer()], {"mask": "box"})
    assert result.read_bytes() == photo.read_bytes() and ctx.applied["regions"] == []
    assert report.problems == []


def test_edits_without_any_action_are_skipped(photo: Path) -> None:
    result, ctx, _, _ = run_tool(photo, [answer(edit())], {"mask": "box"})
    assert result.read_bytes() == photo.read_bytes() and ctx.applied["regions"] == []


def test_a_model_that_cannot_answer_leaves_the_photo_alone_and_says_so(photo: Path) -> None:
    result, ctx, transport, report = run_tool(photo, ["x", "y", "z"], {"mask": "box"})
    assert result.read_bytes() == photo.read_bytes() and len(transport.payloads) == 3
    assert report.problems[-1].fallback and report.problems[-1].action == "left the photo unchanged"
    assert ctx.applied["regions"] == []


def test_a_useless_sam_mask_falls_back_to_the_box_and_says_so(
    photo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_sessions(
        monkeypatch,
        {
            "sam21-small/encoder.onnx": FakeEncoder(),
            "sam21-small/decoder.onnx": FakeDecoder(empty=True),
        },
    )
    result, ctx, _, report = run_tool(photo, [answer(edit(exposure_ev=-0.5))])
    region = ctx.applied["regions"][0]
    assert region["mask"] == "box (sam mask unusable)"
    assert region["sam_coverage"] == 0.0  # the rejected SAM mask covered nothing
    assert region["coverage"] == pytest.approx(0.5, abs=0.05)  # the box that was used instead
    assert report.problems[0].kind == "bad_mask" and report.problems[0].fallback
    assert linear(result)[20, 100, 0] < linear(photo)[20, 100, 0]


def test_a_sam_mask_that_covers_nearly_everything_is_rejected_with_its_coverage(
    photo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_sessions(
        monkeypatch,
        {
            "sam21-small/encoder.onnx": FakeEncoder(),
            "sam21-small/decoder.onnx": FakeDecoder(scale=100.0),
        },
    )
    _, ctx, _, report = run_tool(photo, [answer(edit(exposure_ev=-0.5))])
    region = ctx.applied["regions"][0]
    assert region["mask"] == "box (sam mask unusable)"
    assert region["sam_coverage"] > 0.97  # the rejected mask filled the picture
    assert region["coverage"] == pytest.approx(0.5, abs=0.05)  # the box used instead
    assert report.problems[0].kind == "bad_mask"


def test_sam_is_prompted_with_the_box_in_image_pixels(
    photo: Path, sam: tuple[FakeEncoder, FakeDecoder]
) -> None:
    run_tool(photo, [answer(edit("main_subject", (0.25, 0.2, 0.75, 0.9), contrast=0.2))])
    encoder, decoder = sam
    assert len(encoder.images) == 1
    coords = decoder.calls[0]["point_coords"][0]
    scale = 1024 / WIDTH
    assert np.allclose(coords[0], [0.25 * WIDTH * scale, 0.2 * HEIGHT * scale], atol=1e-3)
    assert np.allclose(coords[1], [0.75 * WIDTH * scale, 0.9 * HEIGHT * scale], atol=1e-3)


# ------------------------------------------------------------- the question asked
def test_one_preview_goes_to_the_model(photo: Path) -> None:
    _, _, transport, _ = run_tool(
        photo, [answer()], {"mask": "box"}, settings=VlmSettings(preview_side=128)
    )
    payload = transport.payloads[0]
    parts = payload["messages"][1]["content"]
    images = [p for p in parts if p["type"] == "image_url"]
    assert len(images) == 1
    data = base64.b64decode(images[0]["image_url"]["url"].split(",", 1)[1])
    assert max(cv2.imdecode(np.frombuffer(data, np.uint8), 1).shape[:2]) == 128
    assert payload["response_format"]["json_schema"]["name"] == "vlm_local"


def test_the_answer_is_cached(photo: Path, tmp_path: Path) -> None:
    cache = tmp_path / "vlm-cache"
    run_tool(photo, [answer(edit(exposure_ev=-0.5))], {"mask": "box"}, cache_dir=cache)
    _, _, transport, report = run_tool(
        photo, [answer(edit(exposure_ev=-0.5))], {"mask": "box"}, cache_dir=cache
    )
    assert transport.payloads == [] and report.cache_hits == 1


# ------------------------------------------------------------------- soft boxes
def test_soft_box_masks_have_a_feathered_edge() -> None:
    rect = box_mask((100, 100), (20, 20, 80, 80), ellipse=False)
    assert rect[50, 50] == 1.0 and rect[5, 5] == 0.0 and rect[50, 95] == 0.0
    assert 0.0 < rect[50, 22] < 1.0  # inside, near the edge
    ellipse = box_mask((100, 100), (20, 20, 80, 80), ellipse=True)
    assert ellipse[50, 50] == 1.0 and ellipse[21, 21] < 0.05  # the corner is outside
    assert ellipse.dtype == np.float32 and ellipse.shape == (100, 100)


def test_only_subject_and_face_masks_are_taken_out_of_the_background(photo: Path) -> None:
    edits = answer(
        edit("sky", (0, 0, 1, 0.5), saturation=0.2),
        edit("background", (0, 0, 1, 1), exposure_ev=-0.5),
    )
    result, ctx, _, _ = run_tool(photo, [edits], {"mask": "box"})
    ratio = linear(result)[20, 100] / linear(photo)[20, 100]
    assert ratio[1] == pytest.approx(2**-0.5, abs=0.06)  # the sky is part of the background
    assert ctx.applied["regions"][1]["mask"] == "box"


# ------------------------------------------------------------------- large photos
def test_masks_are_placed_correctly_on_a_large_photo(tmp_path: Path) -> None:
    # Larger than WORK_SIDE: the mask is made on a downscaled copy and applied at full size.
    height, width = 1600, 2100
    path = tmp_path / "A.tif"
    write_tiff16(path, np.full((height, width, 3), 0.3 * 65535, dtype=np.uint16))
    top = edit(box=(0, 0, 1000, 300), exposure_ev=0.5)  # the model's 0-1000 grid: top 30 %
    result, ctx, _, _ = run_tool(path, [answer(top)], {"mask": "box"})
    before, after = read_image(path), read_image(result)
    assert after.shape == before.shape
    edge = round(0.3 * height)
    # The soft edge fades inwards only, over FEATHER of the box's smaller side.
    fade = round(FEATHER * min(width, edge))
    assert (after[: edge - fade - 3].astype(np.int32) > before[: edge - fade - 3] * 1.08).all()
    assert np.array_equal(after[edge + 5 :], before[edge + 5 :])
    assert ctx.applied["regions"][0]["mask"] == "box"


# ----------------------------------------------------------- a sky has to look like a sky
SKIPPED = "vlm_local: sky skipped: mask not at the top of the frame"


@pytest.mark.parametrize(
    "box",
    [
        (0.0, 0.5, 1.0, 1.0),  # the lower half
        (0.3, 0.4, 0.7, 0.6),  # a window in the middle of a wall
    ],
)
def test_a_sky_mask_that_is_not_at_the_top_is_skipped(photo: Path, box: Any) -> None:
    result, ctx, _, _ = run_tool(
        photo, [answer(edit("sky", box, exposure_ev=-0.5))], {"mask": "box"}
    )
    assert ctx.applied["regions"] == []
    assert SKIPPED in ctx.hints
    assert np.array_equal(read_image(result), read_image(photo))


@pytest.mark.parametrize(
    "box",
    [
        (0.0, 0.0, 1.0, 0.4),
        (0.0, 0.0, 1.0, 0.75),  # a landscape with a low horizon
        (0.0, 0.0, 1.0, 0.9),
        (0.0, 0.0, 1.0, 1.0),  # nothing but sky
    ],
)
def test_a_sky_that_starts_at_the_top_and_centres_in_the_upper_half_is_applied(
    photo: Path, box: Any
) -> None:
    _, ctx, _, _ = run_tool(photo, [answer(edit("sky", box, exposure_ev=-0.5))], {"mask": "box"})
    assert [r["region"] for r in ctx.applied["regions"]] == ["sky"]
    assert SKIPPED not in ctx.hints


def test_a_sam_sky_mask_in_the_lower_half_is_skipped(
    photo: Path, sam: tuple[FakeEncoder, FakeDecoder]
) -> None:
    _, ctx, _, _ = run_tool(photo, [answer(edit("sky", (0, 600, 1000, 1000), exposure_ev=-0.5))])
    assert ctx.applied["regions"] == []
    assert SKIPPED in ctx.hints


def test_skipping_the_sky_leaves_the_other_regions_alone(photo: Path) -> None:
    edits = answer(
        edit("sky", (0.3, 0.4, 0.7, 0.6), exposure_ev=-0.5),
        edit("background", (0, 0.5, 1, 1), exposure_ev=0.3),
    )
    _, ctx, _, _ = run_tool(photo, [edits], {"mask": "box"})
    assert [r["region"] for r in ctx.applied["regions"]] == ["background"]
    assert SKIPPED in ctx.hints


def test_a_foreign_script_in_the_reason_is_removed(
    photo: Path, sam: tuple[FakeEncoder, FakeDecoder]
) -> None:
    item = {**edit(exposure_ev=-0.5), "reason": "too bright 昏 sky"}
    _, ctx, _, _ = run_tool(photo, [answer(item)])
    assert ctx.applied["regions"][0]["reason"] == "too bright sky"

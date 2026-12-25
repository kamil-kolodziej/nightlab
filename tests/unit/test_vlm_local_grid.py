"""`vlm_local`: boxes on the model's 0-1000 grid, SAM masks at the right place, and no
colour-temperature edits on people."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab import vlm
from nightlab.tools.sam import SamSegmenter
from nightlab.tools.vlm_local import SCHEMA_VERSION, _schema
from tests.onnx_fakes import install_sessions
from tests.sam_fakes import FakeDecoder, FakeEncoder
from tests.unit.test_vlm_local import (
    HEIGHT,
    WIDTH,
    answer,
    edit,
    linear,
    make_image,
    run_tool,
)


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


# ------------------------------------------------------------------- prompt, schema
def test_prompt_and_schema_use_the_model_grid() -> None:
    prompt = vlm.load_prompt("vlm_local")
    assert prompt.version >= 2 and SCHEMA_VERSION >= 2
    assert "0 to 1000" in prompt.text and "integer" in prompt.text
    box = _schema(3)["properties"]["edits"]["items"]["properties"]["box"]["items"]
    assert box["minimum"] == 0 and box["maximum"] == 1000


def test_prompt_keeps_temperature_off_people() -> None:
    text = vlm.load_prompt("vlm_local").text
    assert "temperature" in text and "faces" in text
    assert "0 for faces" in text or "faces and main_subject" in text


# ------------------------------------------------------------------ box conversion
def test_boxes_on_the_1000_grid_are_converted_to_fractions(photo: Path) -> None:
    result, ctx, _, report = run_tool(
        photo, [answer(edit(box=(0, 0, 1000, 500), exposure_ev=-0.5))], {"mask": "box"}
    )
    assert report.problems == [] and ctx.hints == []
    region = ctx.applied["regions"][0]
    assert region["box"] == [0.0, 0.0, 1.0, 0.5]
    ratio = linear(result)[20, 100, 0] / linear(photo)[20, 100, 0]
    assert ratio == pytest.approx(2**-0.5, abs=0.04)


def test_values_up_to_1000_are_accepted_and_more_is_not(photo: Path) -> None:
    bad = answer(edit(box=(0, 0, 1001, 500), exposure_ev=-0.5))
    good = answer(edit(box=(0, 0, 1000, 500), exposure_ev=-0.5))
    _, ctx, transport, report = run_tool(photo, [bad, good], {"mask": "box"})
    assert len(transport.payloads) == 2 and report.problems[0].kind == "out_of_range"
    assert ctx.applied["regions"][0]["box"] == [0.0, 0.0, 1.0, 0.5]


def test_fractions_are_still_accepted_and_the_hint_says_so(photo: Path) -> None:
    result, ctx, _, report = run_tool(
        photo, [answer(edit(box=(0.0, 0.0, 1.0, 0.5), exposure_ev=-0.5))], {"mask": "box"}
    )
    assert report.problems == []
    assert ctx.applied["regions"][0]["box"] == [0.0, 0.0, 1.0, 0.5]
    assert len(ctx.hints) == 1 and "0-1" in ctx.hints[0] and "sky" in ctx.hints[0]
    assert linear(result)[20, 100, 0] < linear(photo)[20, 100, 0]


def test_a_box_with_all_values_up_to_one_counts_as_fractions(photo: Path) -> None:
    _, ctx, _, _ = run_tool(
        photo, [answer(edit("background", box=(0, 0, 1, 1), exposure_ev=-0.3))], {"mask": "box"}
    )
    assert ctx.applied["regions"][0]["box"] == [0.0, 0.0, 1.0, 1.0]


def test_a_box_must_have_a_size_on_the_grid(photo: Path) -> None:
    tiny = answer(edit("background", box=(500, 500, 505, 700), exposure_ev=-0.5))
    ok = answer(edit("background", box=(500, 500, 600, 700), exposure_ev=-0.5))
    _, ctx, _, report = run_tool(photo, [tiny, ok], {"mask": "box"})
    assert report.problems and "box" in report.problems[0].detail
    assert ctx.applied["regions"][0]["box"] == [0.5, 0.5, 0.6, 0.7]


# --------------------------------------------------------------------- SAM mapping
def changed(before: Any, after: Any) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(np.abs(after - before).max(axis=-1) > 1e-3)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def test_the_sam_mask_lands_where_the_grid_box_says(
    photo: Path, sam: tuple[FakeEncoder, FakeDecoder]
) -> None:
    """The fake decoder returns a mask only where the prompt box really is (in the encoder's
    1024 square), so the mask exists only if the box was mapped to the right pixels."""
    box = (250, 200, 750, 800)  # on the 0-1000 grid
    result, ctx, _, report = run_tool(photo, [answer(edit("main_subject", box, exposure_ev=-0.5))])
    assert report.problems == [], [p.detail for p in report.problems]
    region = ctx.applied["regions"][0]
    assert region["mask"] == "sam" and region["box"] == [0.25, 0.2, 0.75, 0.8]
    _, decoder = sam
    coords = decoder.calls[0]["point_coords"][0]
    scale = 1024 / WIDTH
    assert np.allclose(coords[0], [0.25 * WIDTH * scale, 0.2 * HEIGHT * scale], atol=1e-3)
    assert np.allclose(coords[1], [0.75 * WIDTH * scale, 0.8 * HEIGHT * scale], atol=1e-3)
    x0, y0, x1, y1 = changed(linear(photo), linear(result))
    assert abs(x0 - 0.25 * WIDTH) <= 6 and abs(x1 - 0.75 * WIDTH) <= 6
    assert abs(y0 - 0.2 * HEIGHT) <= 6 and abs(y1 - 0.8 * HEIGHT) <= 6


def test_a_box_outside_the_image_is_not_turned_into_an_empty_prompt() -> None:
    """A box beyond the image used to be clamped to a corner point, which gives a mask that
    covers nothing."""
    decoder = FakeDecoder()
    segmenter = SamSegmenter(FakeEncoder(), decoder)
    segmenter.encode(np.full((150, 200, 3), 128, dtype=np.uint8))
    with pytest.raises(ValueError, match="outside the image"):
        segmenter.box_mask((300 * 200.0, 200 * 150.0, 900 * 200.0, 800 * 150.0))
    assert decoder.calls == []
    # a box that merely sticks out is clamped as before
    segmenter.box_mask((-20.0, 10.0, 90.0, 80.0))
    assert decoder.calls[0]["point_coords"][0][0] == pytest.approx([0.0, 10.0 * 1024 / 200])


def test_an_unusable_prompt_box_falls_back_to_the_soft_box(
    photo: Path, sam: tuple[FakeEncoder, FakeDecoder], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: Any, box: Any) -> Any:
        raise ValueError("box outside the image")

    monkeypatch.setattr(SamSegmenter, "box_mask", refuse)
    result, ctx, _, report = run_tool(
        photo, [answer(edit("sky", (0, 0, 1000, 500), exposure_ev=-0.5))]
    )
    assert ctx.applied["regions"][0]["mask"] == "box (sam mask unusable)"
    assert report.problems[0].kind == "bad_mask" and report.problems[0].fallback
    assert linear(result)[20, 100, 0] < linear(photo)[20, 100, 0]


# ------------------------------------------------------- no temperature on people
@pytest.mark.parametrize("region", ["faces", "main_subject"])
def test_temperature_on_people_is_clamped_to_zero_and_recorded(photo: Path, region: str) -> None:
    result, ctx, _, report = run_tool(
        photo,
        [answer(edit(region, (250, 200, 750, 800), temperature=0.3, exposure_ev=-0.3))],
        {"mask": "box"},
    )
    applied = ctx.applied["regions"][0]
    assert applied["temperature"] == 0 and applied["exposure_ev"] == -0.3
    problem = report.problems[0]
    assert problem.kind == "clamped" and not problem.fallback
    assert region in problem.detail and "temperature 0.3 -> 0" in problem.detail
    assert linear(result)[60, 100, 0] < linear(photo)[60, 100, 0]  # the rest of the edit is kept


@pytest.mark.parametrize("region", ["faces", "main_subject"])
def test_a_people_edit_with_only_temperature_changes_nothing(photo: Path, region: str) -> None:
    result, ctx, _, report = run_tool(
        photo, [answer(edit(region, (250, 200, 750, 800), temperature=0.3))], {"mask": "box"}
    )
    assert result.read_bytes() == photo.read_bytes() and ctx.applied["regions"] == []
    assert report.problems[0].kind == "clamped"


@pytest.mark.parametrize("region", ["sky", "background"])
def test_temperature_is_allowed_on_sky_and_background(photo: Path, region: str) -> None:
    _, ctx, _, report = run_tool(
        photo, [answer(edit(region, (0, 0, 1000, 500), temperature=0.3))], {"mask": "box"}
    )
    assert ctx.applied["regions"][0]["temperature"] == 0.3 and report.problems == []

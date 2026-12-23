"""The `level` tool: horizon detection, rotation and the inner crop."""

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from nightlab.tools.crop_level import LevelTool, line_angle
from nightlab.tools.imageio import read_image, write_jpeg, write_tiff16

HEIGHT, WIDTH = 600, 900


def horizon_scene(tilt_deg: float, span: tuple[float, float] = (0.0, 1.0)) -> Any:
    """Bright sky over dark ground; the border runs at `tilt_deg` (positive: down to the right).

    Only the part of the width inside `span` is tilted; elsewhere the picture is flat texture.
    """
    rng = np.random.default_rng(3)
    image = np.full((HEIGHT, WIDTH, 3), 200, dtype=np.float32)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    border = HEIGHT / 2 + (xs - WIDTH / 2) * math.tan(math.radians(tilt_deg))
    ground = ys > border
    if span != (0.0, 1.0):
        outside = (xs < span[0] * WIDTH) | (xs > span[1] * WIDTH)
        ground &= ~outside
    image[ground] = 60
    image += rng.normal(0, 2.0, image.shape).astype(np.float32)
    return (np.clip(image, 1, 254) * 257).astype(np.uint16)


def border_angle(bgr16: Any) -> float:
    """Measured tilt (degrees) of the sky/ground border, from two columns."""
    gray = bgr16[:, :, 1].astype(np.float32) / 257
    width = gray.shape[1]
    rows = []
    for x in (int(width * 0.2), int(width * 0.8)):
        column = cv2.GaussianBlur(gray[:, x - 2 : x + 3].mean(axis=1), (1, 0), 2).ravel()
        rows.append(float(np.argmax(-np.diff(column))))
    return math.degrees(math.atan2(rows[1] - rows[0], width * 0.6))


def run(tmp_path: Path, image: Any, ctx_factory: Any, **options: Any) -> tuple[Path, Any]:
    source = tmp_path / "in" / "H1.tif"
    source.parent.mkdir(exist_ok=True)
    write_tiff16(source, image)
    out_dir = tmp_path / "out"
    out_dir.mkdir(exist_ok=True)
    ctx = ctx_factory(options, [], "tiff")
    return LevelTool().run(source, out_dir, ctx), ctx


def test_declaration() -> None:
    tool = LevelTool()
    assert tool.name == "level" and tool.steps == {"crop"} and tool.produces is None
    assert tool.accepts == {"tiff", "jpeg"}
    assert not (tool.requires_packages or tool.requires_programs or tool.requires_models)


@pytest.mark.parametrize("tilt", [3.0, -2.0])
def test_a_tilted_horizon_is_levelled_without_borders(
    tmp_path: Path, ctx_factory: Any, tilt: float
) -> None:
    source = horizon_scene(tilt)
    assert abs(border_angle(source) - tilt) < 0.3  # the helper measures what we think it does
    result, ctx = run(tmp_path, source, ctx_factory)
    out = read_image(result)
    assert abs(border_angle(out)) < 0.3
    assert out.dtype == np.uint16 and out.min() > 0  # no empty (black) corners
    assert out.shape[0] < HEIGHT and out.shape[1] < WIDTH  # cropped
    assert out.shape[1] / out.shape[0] == pytest.approx(WIDTH / HEIGHT, abs=0.01)
    assert ctx.hints and "levelled" in ctx.hints[0]


def test_no_lines_leaves_the_file_and_gives_a_hint(tmp_path: Path, ctx_factory: Any) -> None:
    rng = np.random.default_rng(0)
    noise = (rng.random((HEIGHT, WIDTH, 3)) * 65535).astype(np.uint16)
    result, ctx = run(tmp_path, noise, ctx_factory)
    assert ctx.hints == ["horizon not detected"]
    assert result.read_bytes() == (tmp_path / "in" / "H1.tif").read_bytes()


def test_angle_beyond_the_limit_is_left_alone(tmp_path: Path, ctx_factory: Any) -> None:
    result, ctx = run(tmp_path, horizon_scene(8.0), ctx_factory)
    assert ctx.hints == ["horizon not detected"]
    assert result.read_bytes() == (tmp_path / "in" / "H1.tif").read_bytes()
    corrected, _ = run(tmp_path, horizon_scene(8.0), ctx_factory, max_angle=10)
    assert abs(border_angle(read_image(corrected))) < 0.4


def test_level_horizon_is_left_alone_without_a_hint(tmp_path: Path, ctx_factory: Any) -> None:
    result, ctx = run(tmp_path, horizon_scene(0.0), ctx_factory)
    assert ctx.hints == []
    assert result.read_bytes() == (tmp_path / "in" / "H1.tif").read_bytes()


def test_min_confidence(tmp_path: Path, ctx_factory: Any) -> None:
    short = horizon_scene(3.0, span=(0.35, 0.65))  # the tilted border is only 30 % of the width
    _, ctx = run(tmp_path, short, ctx_factory)
    assert ctx.hints == ["horizon not detected"]
    ctx = run(tmp_path, short, ctx_factory, min_confidence=0.15)[1]
    assert ctx.hints and "levelled" in ctx.hints[0]


def test_jpeg_in_jpeg_out(tmp_path: Path, ctx_factory: Any) -> None:
    source = tmp_path / "in.jpg"
    write_jpeg(source, (horizon_scene(3.0) // 257).astype(np.uint8), 95)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = LevelTool().run(source, out_dir, ctx_factory({}, [], "jpeg"))
    out = read_image(result)
    assert result.name == "in.jpg" and out.dtype == np.uint8 and out.shape[0] < HEIGHT


def test_option_validation() -> None:
    check = LevelTool().validate_options
    assert check({"max_angle": 5, "min_confidence": 0.5}) == []
    assert check({"max_angle": 0}) and check({"max_angle": 30}) and check({"min_confidence": 0})
    assert check({"min_confidence": 1.5}) and check({"max_angle": True}) and check({"nope": 1})


def stripes(tilt_deg: float) -> Any:
    """Floorboard-like texture: many parallel bands, tilted."""
    rng = np.random.default_rng(4)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    along = ys - (xs - WIDTH / 2) * math.tan(math.radians(tilt_deg))
    image = np.where((along // 24).astype(int) % 2 == 0, 200.0, 60.0)[:, :, None].repeat(3, 2)
    image = image + rng.normal(0, 2.0, image.shape)
    return (np.clip(image, 1, 254) * 257).astype(np.uint16)


@pytest.mark.parametrize("tilt", [3.0, 0.0])
def test_stripe_texture_is_not_a_horizon(tmp_path: Path, ctx_factory: Any, tilt: float) -> None:
    result, ctx = run(tmp_path, stripes(tilt), ctx_factory)
    assert ctx.hints in (["horizon not detected"], [])
    assert result.read_bytes() == (tmp_path / "in" / "H1.tif").read_bytes()


def test_line_angle_is_independent_of_endpoint_order() -> None:
    assert line_angle(0, 0, 100, 5) == pytest.approx(line_angle(100, 5, 0, 0))
    assert line_angle(0, 0, 100, 5) == pytest.approx(math.degrees(math.atan2(5, 100)))
    assert line_angle(100, 0, 0, -5) == pytest.approx(line_angle(0, -5, 100, 0))
    assert -90 < line_angle(10, 10, 10, 0) <= 90


@pytest.mark.parametrize(("tilt", "direction"), [(3.0, "counter-clockwise"), (-2.0, "clockwise")])
def test_the_hint_names_the_direction(
    tmp_path: Path, ctx_factory: Any, tilt: float, direction: str
) -> None:
    # A border running down to the right (positive tilt) is levelled by turning the picture
    # counter-clockwise; test_a_tilted_horizon_is_levelled_without_borders checks the result.
    _, ctx = run(tmp_path, horizon_scene(tilt), ctx_factory)
    assert ctx.hints[0].startswith(f"level: rotated {abs(tilt):.1f} degrees {direction}")

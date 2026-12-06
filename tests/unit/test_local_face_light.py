"""The `face_light` tool (face detector mocked)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab.faces import Face
from nightlab.tools.colour import srgb_decode
from nightlab.tools.imageio import read_image, write_jpeg, write_tiff16
from nightlab.tools.local_face_light import FaceLight, face_mask
from tests.onnx_fakes import install_detector, yunet_row

HEIGHT, WIDTH = 300, 400
FACE = (150, 100, 100, 120)  # x, y, w, h


def scene(face_level: float = 0.25, background: float = 0.5) -> Any:
    """16-bit BGR: grey surroundings with a (darker) square where the pretend face is."""
    image = np.full((HEIGHT, WIDTH, 3), background, dtype=np.float32)
    x, y, w, h = FACE
    image[y : y + h, x : x + w] = face_level
    return (image * 65535).astype(np.uint16)


def run(tmp_path: Path, image: Any, ctx_factory: Any, **options: Any) -> tuple[Path, Any]:
    source = tmp_path / "in" / "F1.tif"
    source.parent.mkdir(exist_ok=True)
    write_tiff16(source, image)
    out_dir = tmp_path / "out"
    out_dir.mkdir(exist_ok=True)
    ctx = ctx_factory(options, [], "tiff")
    return FaceLight().run(source, out_dir, ctx), ctx


def linear(path: Path) -> Any:
    return srgb_decode(read_image(path).astype(np.float32) / 65535)


def with_face(monkeypatch: pytest.MonkeyPatch) -> Any:
    x, y, w, h = FACE
    return install_detector(monkeypatch, lambda img: [yunet_row(x, y, w, h)])


def test_declaration() -> None:
    tool = FaceLight()
    assert tool.name == "face_light" and tool.steps == {"local"}
    assert tool.accepts == {"tiff", "jpeg"} and tool.produces is None
    assert tool.requires_models == ("yunet",) and not tool.requires_packages


def test_dark_face_is_lifted_inside_the_mask_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    with_face(monkeypatch)
    source = scene()
    result, ctx = run(tmp_path, source, ctx_factory)
    before = srgb_decode(source.astype(np.float32) / 65535)
    after = linear(result)
    cx, cy = FACE[0] + FACE[2] // 2, FACE[1] + FACE[3] // 2
    lift = after[cy, cx, 1] / before[cy, cx, 1]
    assert 1.05 < lift <= 2**0.3 * 1.01  # brighter, never more than the +0.3 EV limit
    assert np.allclose(after[:20], before[:20], atol=1e-3)  # far away: untouched
    assert np.allclose(after[:, :20], before[:, :20], atol=1e-3)
    assert ctx.hints and "face" in ctx.hints[0]


def test_mask_is_a_feathered_ellipse() -> None:
    face = Face(150, 100, 100, 120, 0.9, ((0.0, 0.0),) * 5)
    mask = face_mask((HEIGHT, WIDTH), face)
    assert mask.shape == (HEIGHT, WIDTH) and mask.dtype == np.float32
    cx, cy = 200, 160
    assert mask[cy, cx] == pytest.approx(1.0, abs=0.01)
    assert mask[0, 0] == 0 and mask[:, :20].max() < 1e-3
    row = mask[cy, cx:]  # centre to the right: falls off monotonically and smoothly
    assert np.all(np.diff(row) <= 1e-6) and np.abs(np.diff(row)).max() < 0.1
    column = mask[cy:, cx]
    assert np.all(np.diff(column) <= 1e-6) and np.abs(np.diff(column)).max() < 0.1
    assert 0.01 < mask[cy, 150 - 5] < 0.99  # the box edge is inside the feather, not a step


def test_face_that_is_not_darker_is_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    with_face(monkeypatch)
    source = scene(face_level=0.55, background=0.5)
    result, ctx = run(tmp_path, source, ctx_factory)
    assert ctx.hints == []
    assert (tmp_path / "in" / "F1.tif").read_bytes() == result.read_bytes()


def test_no_faces_leaves_the_file_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    install_detector(monkeypatch, lambda img: [])
    result, ctx = run(tmp_path, scene(), ctx_factory)
    assert ctx.hints == [] and result.read_bytes() == (tmp_path / "in" / "F1.tif").read_bytes()


def test_16_bit_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    with_face(monkeypatch)
    result, _ = run(tmp_path, scene(), ctx_factory)
    assert read_image(result).dtype == np.uint16


def test_amount_and_min_gap_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    with_face(monkeypatch)
    cx, cy = FACE[0] + FACE[2] // 2, FACE[1] + FACE[3] // 2
    small = linear(run(tmp_path, scene(), ctx_factory, amount=0.1)[0])[cy, cx, 1]
    big = linear(run(tmp_path, scene(), ctx_factory, amount=0.6)[0])[cy, cx, 1]
    assert big > small > srgb_decode(np.float32(0.25))
    skipped, ctx = run(tmp_path, scene(), ctx_factory, min_gap=5.0)
    assert ctx.hints == [] and skipped.read_bytes() == (tmp_path / "in" / "F1.tif").read_bytes()


def test_bright_pixels_do_not_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    with_face(monkeypatch)
    image = scene()
    x, y = FACE[:2]
    image[y + 10 : y + 20, x + 10 : x + 20] = 65535  # a specular highlight on the face
    result, _ = run(tmp_path, image, ctx_factory)
    assert read_image(result)[y + 15, x + 15, 1] == 65535
    assert read_image(result).max() == 65535


def test_jpeg_in_jpeg_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    with_face(monkeypatch)
    source = tmp_path / "in" / "J1.jpg"
    source.parent.mkdir()
    write_jpeg(source, (scene() // 257).astype(np.uint8), 95)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = FaceLight().run(source, out_dir, ctx_factory({}, [], "jpeg"))
    assert result.name == "J1.jpg" and read_image(result).dtype == np.uint8


def test_option_validation() -> None:
    check = FaceLight().validate_options
    assert check({"amount": 0.3, "min_gap": 0.5}) == []
    assert check({"amount": 0}) and check({"amount": 3.5}) and check({"min_gap": -1})
    assert check({"amount": True}) and check({"nope": 1})


def test_work_is_limited_to_the_face_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    """No full-frame luminance/mask arrays per face: only the (reduced) median is global."""
    from nightlab.tools import local_face_light

    with_face(monkeypatch)
    seen: list[tuple[int, ...]] = []
    real = local_face_light.luminance

    def spy(image: Any) -> Any:
        seen.append(tuple(image.shape[:2]))
        return real(image)

    monkeypatch.setattr(local_face_light, "luminance", spy)
    big = np.full((1200, 1600, 3), 30000, dtype=np.uint16)
    x, y, w, h = FACE
    big[y : y + h, x : x + w] = 8000
    run(tmp_path, big, ctx_factory)
    assert (1200, 1600) not in seen


def test_window_is_built_with_broadcasting_not_a_coordinate_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Forbidden:
        def __getitem__(self, key: object) -> None:
            raise AssertionError("np.mgrid builds two full int64 grids")

    monkeypatch.setattr(np, "mgrid", Forbidden())
    face = Face(150, 100, 100, 120, 0.9, ((0.0, 0.0),) * 5)
    mask = face_mask((HEIGHT, WIDTH), face)
    assert mask.dtype == np.float32 and mask[160, 200] == pytest.approx(1.0, abs=0.01)

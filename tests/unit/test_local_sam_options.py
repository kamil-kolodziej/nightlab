"""`sky` with `mask = "sam"` and `face_light` with `faces = "sam"` (fake models)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab.tools.imageio import read_image, write_tiff16
from nightlab.tools.local_face_light import FaceLight
from nightlab.tools.local_sky import SkyTool
from tests.onnx_fakes import install_sessions
from tests.sam_fakes import FakeDecoder, FakeEncoder
from tests.unit.test_local_face_light import FACE, with_face
from tests.unit.test_local_face_light import scene as face_scene
from tests.unit.test_local_sky import HORIZON, WIDTH, luma, segmentation
from tests.unit.test_local_sky import scene as sky_scene


def sam_sessions(empty: bool = False) -> tuple[FakeEncoder, FakeDecoder, dict[str, Any]]:
    encoder, decoder = FakeEncoder(), FakeDecoder(empty=empty)
    return encoder, decoder, {
        "sam21-small/encoder.onnx": encoder,
        "sam21-small/decoder.onnx": decoder,
    }  # fmt: skip


def run_tool(tool: Any, name: str, tmp_path: Path, image: Any, ctx_factory: Any, **options: Any):  # type: ignore[no-untyped-def]
    source = tmp_path / "in" / name
    source.parent.mkdir(exist_ok=True)
    write_tiff16(source, image)
    out_dir = tmp_path / "out"
    out_dir.mkdir(exist_ok=True)
    ctx = ctx_factory(options, [], "tiff")
    return tool.run(source, out_dir, ctx), ctx


# ------------------------------------------------------------------------ options
def test_sky_mask_option_and_requirements() -> None:
    tool = SkyTool()
    assert tool.validate_options({"mask": "sam"}) == []
    assert tool.validate_options({"mask": "segformer"}) == []
    assert any("mask must be" in e for e in tool.validate_options({"mask": "magic"}))
    assert tool.requirements_for({}) == {}
    assert tool.requirements_for({"mask": "sam"}) == {"models": ("sam21-small",)}


def test_face_light_faces_option_and_requirements() -> None:
    tool = FaceLight()
    assert tool.validate_options({"faces": "sam"}) == []
    assert tool.validate_options({"faces": "yunet"}) == []
    assert any("faces must be" in e for e in tool.validate_options({"faces": "magic"}))
    assert tool.requirements_for({}) == {}
    assert tool.requirements_for({"faces": "sam"}) == {
        "packages": ("onnxruntime",),
        "models": ("sam21-small",),
    }


# --------------------------------------------------------------------------- sky
def test_sky_with_sam_darkens_the_sky_and_leaves_the_ground(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    encoder, decoder, sessions = sam_sessions()
    install_sessions(monkeypatch, {"segformer-b0-ade": segmentation(), **sessions})
    source = sky_scene()
    result, ctx = run_tool(SkyTool(), "S1.tif", tmp_path, source, ctx_factory, mask="sam")
    before = source.astype(np.float32) / 65535 @ np.array([0.114, 0.587, 0.299], np.float32)
    after = luma(result)
    assert after[40:120].mean() < before[40:120].mean() * 0.95
    assert np.abs(after[220:] - before[220:]).max() < 0.01
    assert len(encoder.images) == 1
    # SAM was prompted with a box around the sky found by the segmentation
    coords = decoder.calls[0]["point_coords"][0] / (1024 / WIDTH)
    assert coords[0][0] <= 5 and coords[0][1] <= 5
    assert coords[1][0] >= WIDTH - 8 and HORIZON - 12 <= coords[1][1] <= HORIZON + 12
    assert ctx.hints == []


def test_sky_falls_back_to_the_segmentation_when_sam_disagrees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    _, _, sessions = sam_sessions(empty=True)
    install_sessions(monkeypatch, {"segformer-b0-ade": segmentation(), **sessions})
    source = sky_scene()
    result, ctx = run_tool(SkyTool(), "S1.tif", tmp_path, source, ctx_factory, mask="sam")
    before = source.astype(np.float32) / 65535 @ np.array([0.114, 0.587, 0.299], np.float32)
    assert luma(result)[40:120].mean() < before[40:120].mean() * 0.95  # still darkened
    assert any("SAM" in hint for hint in ctx.hints)


def test_default_sky_does_not_touch_sam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    encoder, _, sessions = sam_sessions()
    install_sessions(monkeypatch, {"segformer-b0-ade": segmentation(), **sessions})
    run_tool(SkyTool(), "S1.tif", tmp_path, sky_scene(), ctx_factory)
    assert encoder.images == []


# --------------------------------------------------------------------- face_light
def test_face_light_with_sam_uses_the_sam_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    encoder, decoder, sessions = sam_sessions()
    install_sessions(monkeypatch, sessions)
    with_face(monkeypatch)
    source = face_scene()
    result, ctx = run_tool(FaceLight(), "F1.tif", tmp_path, source, ctx_factory, faces="sam")
    assert len(encoder.images) == 1 and len(decoder.calls) == 1
    x, y = FACE[:2]
    before = read_image(tmp_path / "in" / "F1.tif").astype(np.float32)
    after = read_image(result).astype(np.float32)
    corner = (y + 4, x + 4)  # inside the face box, outside the ellipse of the default mask
    assert after[corner][1] > before[corner][1] * 1.02
    assert np.allclose(after[:20], before[:20], atol=40)
    assert ctx.hints and "face" in ctx.hints[0]


def test_face_light_without_sam_keeps_the_ellipse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    encoder, _, sessions = sam_sessions()
    install_sessions(monkeypatch, sessions)
    with_face(monkeypatch)
    source = face_scene()
    result, _ = run_tool(FaceLight(), "F1.tif", tmp_path, source, ctx_factory)
    x, y = FACE[:2]
    before = read_image(tmp_path / "in" / "F1.tif").astype(np.float32)
    after = read_image(result).astype(np.float32)
    assert after[y + 4, x + 4][1] == pytest.approx(before[y + 4, x + 4][1], rel=0.03)
    assert encoder.images == []


def test_face_light_falls_back_to_the_ellipse_for_an_unusable_sam_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    _, _, sessions = sam_sessions(empty=True)
    install_sessions(monkeypatch, sessions)
    with_face(monkeypatch)
    result, ctx = run_tool(FaceLight(), "F1.tif", tmp_path, face_scene(), ctx_factory, faces="sam")
    x, y, w, h = FACE
    after = read_image(result).astype(np.float32)
    before = read_image(tmp_path / "in" / "F1.tif").astype(np.float32)
    assert after[y + h // 2, x + w // 2][1] > before[y + h // 2, x + w // 2][1] * 1.05  # lifted
    assert any("SAM" in hint for hint in ctx.hints)

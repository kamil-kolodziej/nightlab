"""The `nafnet` tool: RGB denoise with a tiled ONNX model (fake sessions)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab.tools import nafnet
from nightlab.tools.colour import srgb_decode
from nightlab.tools.imageio import read_icc_profile, read_image, write_jpeg, write_tiff16
from nightlab.tools.nafnet import NafnetTool, denoise_rgb
from tests.conftest import gradient_bgr, srgb_profile_bytes
from tests.onnx_fakes import FakeSession, install_sessions

MODEL = "denoise-nafnet/model.onnx"


def identity_model(calls: list[Any] | None = None, scale: float = 1.0) -> FakeSession:
    def compute(feeds: Any) -> list[Any]:
        if calls is not None:
            calls.append(feeds["input"].copy())
        return [(feeds["input"] * np.float32(scale)).astype(np.float32)]

    return FakeSession(compute, "input", (1, 3, 768, 768), output_shapes=[(1, 3, 768, 768)])


@pytest.fixture(autouse=True)
def small_tiles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nafnet, "TILE", 64)
    monkeypatch.setattr(nafnet, "OVERLAP", 8)


def test_module_constants_follow_the_model_contract() -> None:
    assert (nafnet.DEFAULT_TILE, nafnet.DEFAULT_OVERLAP) == (768, 64)


def scene(height: int = 150, width: int = 130) -> Any:
    return np.clip(gradient_bgr(height, width) * 0.9 + 0.05, 0, 1)


def test_identity_model_returns_the_image_across_many_tiles() -> None:
    image = scene()
    result = denoise_rgb(image, identity_model(), 1.0)
    assert result.shape == image.shape and result.dtype == np.float32
    assert np.abs(result - image).max() < 1e-5


def test_model_input_is_planar_srgb_encoded_and_clamped() -> None:
    calls: list[Any] = []
    image = np.full((40, 50, 3), 0.5, dtype=np.float32)
    image[0, 0] = (1.0, 1.0, 1.0)
    denoise_rgb(image, identity_model(calls), 1.0)
    assert calls[0].shape == (1, 3, 64, 64)
    assert calls[0].max() <= 1.0 and calls[0].min() >= 0.0
    # channel order of the model is RGB: put distinct values into B, G, R
    calls.clear()
    colour = np.empty((40, 50, 3), dtype=np.float32)
    colour[...] = (0.2, 0.5, 0.8)  # B, G, R
    denoise_rgb(colour, identity_model(calls), 1.0)
    centre = calls[0][0, :, 32, 32]
    assert centre == pytest.approx([0.8, 0.5, 0.2], abs=1e-6)


def test_bright_images_are_fed_to_the_model_as_they_are() -> None:
    calls: list[Any] = []
    image = scene()
    denoise_rgb(image, identity_model(calls), 1.0)
    assert not nafnet.has_deep_shadows(image)
    assert np.allclose(calls[0][0, 0, 8:56, 8:56], image[0:48, 0:48, 2], atol=1e-6)


def test_dark_images_get_the_shadow_boost_and_it_is_undone() -> None:
    calls: list[Any] = []
    image = np.full((100, 90, 3), 0.01, dtype=np.float32)  # linear ~0.0008: deep shadows
    assert nafnet.has_deep_shadows(image)
    result = denoise_rgb(image, identity_model(calls), 1.0)
    # sqrt in linear light makes the model input much brighter than the file value
    assert calls[0].mean() > 0.15
    assert np.abs(result - image).max() < 2e-3


def test_boost_needs_a_tenth_of_the_pixels_to_be_dark() -> None:
    image = np.full((320, 320, 3), 0.5, dtype=np.float32)  # 20 sampled rows
    image[:16] = 0.01  # one sampled row dark: 5 %
    assert not nafnet.has_deep_shadows(image)
    image[:48] = 0.01  # three sampled rows dark: 15 %
    assert nafnet.has_deep_shadows(image)


def test_strength_blends_with_the_original() -> None:
    image = scene()
    flat = identity_model(scale=0.0)  # a "denoiser" that returns black
    assert np.abs(denoise_rgb(image, flat, 0.0) - image).max() == 0.0
    half = denoise_rgb(image, flat, 0.5)
    assert np.abs(half - 0.5 * image).max() < 1e-5


def test_output_is_clipped_to_the_valid_range() -> None:
    image = scene()
    result = denoise_rgb(image, identity_model(scale=3.0), 1.0)
    assert result.min() >= 0.0 and result.max() <= 1.0


# ------------------------------------------------------------------------ the tool
def make_tiff(path: Path) -> Path:
    img = (scene() * 65535).astype(np.uint16)
    write_tiff16(path, img, srgb_profile_bytes())
    return path


def test_tool_metadata_and_requirements() -> None:
    tool = NafnetTool()
    assert tool.name == "nafnet" and tool.steps == frozenset({"develop"})
    assert tool.accepts == frozenset({"tiff", "jpeg"}) and tool.produces is None
    assert tool.requires_packages == ("onnxruntime",)
    assert tool.requires_models == ("denoise-nafnet",)


def test_tool_keeps_16_bit_and_the_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    install_sessions(monkeypatch, {MODEL: identity_model()})
    source = make_tiff(tmp_path / "A.tif")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    ctx = ctx_factory({})
    result = NafnetTool().run(source, out_dir, ctx)
    assert result.parent == out_dir and result.suffix == ".tif"
    image = read_image(result)
    assert image.dtype == np.uint16
    assert np.abs(image.astype(int) - read_image(source).astype(int)).max() <= 2
    assert read_icc_profile(result) == srgb_profile_bytes()
    assert ctx.applied == {"strength": 1.0, "shadow_boost": False}


def test_tool_handles_jpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    install_sessions(monkeypatch, {MODEL: identity_model()})
    source = tmp_path / "A.jpg"
    write_jpeg(source, (scene() * 255).astype(np.uint8), 95)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = NafnetTool().run(source, out_dir, ctx_factory({"strength": 0.5}, kind="jpeg"))
    assert result.suffix == ".jpg" and read_image(result).dtype == np.uint8


def test_strength_zero_copies_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    install_sessions(monkeypatch, {})  # no model may be needed
    source = make_tiff(tmp_path / "A.tif")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = NafnetTool().run(source, out_dir, ctx_factory({"strength": 0}))
    assert result.read_bytes() == source.read_bytes()


@pytest.mark.parametrize(
    "options, message",
    [
        ({"nope": 1}, "unknown option 'nope'"),
        ({"strength": 1.2}, "strength"),
        ({"strength": -1}, "strength"),
        ({"strength": True}, "strength"),
        ({"strength": "x"}, "strength"),
    ],
)
def test_option_validation(options: dict[str, Any], message: str) -> None:
    assert any(message in e for e in NafnetTool().validate_options(options))


def test_srgb_helper_is_used_consistently() -> None:
    assert float(srgb_decode(np.array([0.5], dtype=np.float32))[0]) == pytest.approx(
        0.2140, abs=1e-3
    )


def test_non_finite_model_output_is_an_error() -> None:
    from nightlab.tools.rawdenoise import ModelOutputError

    nan = identity_model(scale=float("nan"))
    with pytest.raises(ModelOutputError, match="not finite"):
        denoise_rgb(scene(), nan, 1.0)


def test_the_shadow_decision_is_made_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real = nafnet.has_deep_shadows
    monkeypatch.setattr(nafnet, "has_deep_shadows", lambda image: calls.append(1) or real(image))
    denoise_rgb(scene(), identity_model(), 1.0)
    assert calls == [1]
    calls.clear()
    denoise_rgb(scene(), identity_model(), 1.0, boost=True)
    assert calls == []

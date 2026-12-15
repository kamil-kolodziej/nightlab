"""The `sky` tool (segmentation model mocked)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab.tools.imageio import read_image, write_jpeg, write_tiff16
from nightlab.tools.local_sky import SKY_CLASS, SkyTool
from tests.onnx_fakes import FakeSession, install_sessions

HEIGHT, WIDTH = 400, 600
HORIZON = 160  # the real sky/ground edge, in image rows


def scene() -> Any:
    """Bright, slightly textured sky above a darker ground, as 16-bit BGR."""
    rng = np.random.default_rng(1)
    image = np.empty((HEIGHT, WIDTH, 3), dtype=np.float32)
    image[:HORIZON] = (0.75, 0.6, 0.45)  # sky (BGR: bluish)
    image[HORIZON:] = (0.35, 0.45, 0.3)  # ground (bright enough that a darkening would show)
    image += rng.normal(0, 0.004, image.shape).astype(np.float32)
    return (np.clip(image, 0, 1) * 65535).astype(np.uint16)


def segmentation(has_sky: bool = True, shift: int = 0) -> FakeSession:
    """Logits that call every bright pixel of the (resized, normalised) input sky.

    `shift` moves the sky/ground boundary down by that many rows of the 128-px output grid, so
    the mask is blocky and misplaced, as a real model's output is.
    """

    def compute(feeds: Any) -> list[Any]:
        pixels = feeds["pixel_values"]
        luma = pixels[0].mean(axis=0)  # (512, 512), normalised: bright sky is positive
        grid = luma.reshape(128, 4, 128, 4).mean(axis=(1, 3))
        bright = grid > 0.2
        if shift:
            bright = np.roll(bright, shift, axis=0)
            bright[:shift] = True
        logits = np.full((1, 150, 128, 128), -10.0, dtype=np.float32)
        logits[0, 0] = np.where(bright, -10.0, 10.0)  # "wall" on the ground
        if has_sky:
            logits[0, SKY_CLASS] = np.where(bright, 10.0, -10.0)
        return [logits]

    return FakeSession(compute, "pixel_values", (1, 3, 512, 512), [(1, 150, 128, 128)])


def run(tmp_path: Path, image: Any, ctx_factory: Any, **options: Any) -> tuple[Path, Any]:
    source = tmp_path / "in" / "S1.tif"
    source.parent.mkdir(exist_ok=True)
    write_tiff16(source, image)
    out_dir = tmp_path / "out"
    out_dir.mkdir(exist_ok=True)
    ctx = ctx_factory(options, [], "tiff")
    return SkyTool().run(source, out_dir, ctx), ctx


def luma(path: Path) -> Any:
    bgr = read_image(path).astype(np.float32) / 65535
    return bgr @ np.array([0.114, 0.587, 0.299], dtype=np.float32)


def test_declaration() -> None:
    tool = SkyTool()
    assert tool.name == "sky" and tool.steps == {"local"} and tool.produces is None
    assert tool.accepts == {"tiff", "jpeg"}
    assert tool.requires_packages == ("onnxruntime",)
    assert tool.requires_models == ("segformer-b0-ade",)


def test_sky_class_is_the_ade20k_sky() -> None:
    assert SKY_CLASS == 2


def test_sky_is_darkened_and_ground_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    install_sessions(monkeypatch, {"segformer-b0-ade": segmentation()})
    source = scene()
    result, ctx = run(tmp_path, source, ctx_factory)
    before = source.astype(np.float32) / 65535 @ np.array([0.114, 0.587, 0.299], np.float32)
    after = luma(result)
    assert after[40:120].mean() < before[40:120].mean() * 0.95  # sky: darker
    assert np.abs(after[220:] - before[220:]).max() < 0.01  # ground: untouched
    assert ctx.hints == [] and read_image(result).dtype == np.uint16


def test_no_overshoot_at_the_edge_even_with_a_misplaced_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    install_sessions(monkeypatch, {"segformer-b0-ade": segmentation(shift=2)})
    source = scene()
    result, _ = run(tmp_path, source, ctx_factory)
    before = source.astype(np.float32) / 65535 @ np.array([0.114, 0.587, 0.299], np.float32)
    after = luma(result)
    ground = slice(HORIZON + 2, HEIGHT)  # the mask is ~6 px off; the edge-aware refinement wins
    assert np.abs(after[ground] - before[ground]).max() < 0.03
    assert after[HORIZON + 2 :].max() <= before[HORIZON + 2 :].max() + 0.03  # no bright halo


def test_no_sky_gives_a_hint_and_an_unchanged_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    install_sessions(monkeypatch, {"segformer-b0-ade": segmentation(has_sky=False)})
    result, ctx = run(tmp_path, scene(), ctx_factory)
    assert ctx.hints == ["no sky detected"]
    assert result.read_bytes() == (tmp_path / "in" / "S1.tif").read_bytes()


def test_model_input_is_normalised_rgb_at_512(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    session = segmentation()
    install_sessions(monkeypatch, {"segformer-b0-ade": session})
    run(tmp_path, scene(), ctx_factory)
    fed = session.calls[0]["pixel_values"]
    assert fed.shape == (1, 3, 512, 512) and fed.dtype == np.float32
    # the ground is dark: all normalised channels are negative there, the sky is not
    assert fed[0, :, 500, 256].max() < 0 < fed[0, :, 10, 256].max()


def test_options_change_the_strength(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    install_sessions(monkeypatch, {"segformer-b0-ade": segmentation()})
    mild = luma(run(tmp_path, scene(), ctx_factory, darken=0.1, contrast=0.0)[0])
    strong = luma(run(tmp_path, scene(), ctx_factory, darken=1.0, contrast=0.0)[0])
    assert strong[40:120].mean() < mild[40:120].mean() - 0.05


def test_min_fraction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any) -> None:
    install_sessions(monkeypatch, {"segformer-b0-ade": segmentation()})
    _, ctx = run(tmp_path, scene(), ctx_factory, min_fraction=0.9)
    assert ctx.hints == ["no sky detected"]


def test_jpeg_in_jpeg_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    install_sessions(monkeypatch, {"segformer-b0-ade": segmentation()})
    source = tmp_path / "in" / "J1.jpg"
    source.parent.mkdir()
    write_jpeg(source, (scene() // 257).astype(np.uint8), 95)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = SkyTool().run(source, out_dir, ctx_factory({}, [], "jpeg"))
    assert result.name == "J1.jpg" and read_image(result).dtype == np.uint8


def test_option_validation() -> None:
    check = SkyTool().validate_options
    assert check({"darken": 0.3, "contrast": 0.3, "saturation": 0.1, "min_fraction": 0.05}) == []
    assert check({"darken": -1}) and check({"darken": 5}) and check({"contrast": 2})
    assert check({"saturation": -1}) and check({"min_fraction": 1.5}) and check({"nope": 1})
    assert check({"darken": True})


def test_large_images_get_their_mask_at_reduced_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    import cv2

    from nightlab.tools import local_sky

    install_sessions(monkeypatch, {"segformer-b0-ade": segmentation()})
    sizes: list[tuple[int, ...]] = []
    real = local_sky.guided_filter

    def spy(guide: Any, source: Any, radius: int, eps: float) -> Any:
        sizes.append(tuple(guide.shape))
        return real(guide, source, radius, eps)

    monkeypatch.setattr(local_sky, "guided_filter", spy)
    small = scene()
    big = cv2.resize(small, (WIDTH * 4, HEIGHT * 4), interpolation=cv2.INTER_LINEAR)
    ramp = np.linspace(0.75, 1.1, HORIZON * 4, dtype=np.float32)[:, None, None]  # a real sky varies
    big[: HORIZON * 4] = np.clip(big[: HORIZON * 4] * ramp, 0, 65535).astype(np.uint16)
    result, _ = run(tmp_path, big, ctx_factory)
    assert sizes and max(max(s) for s in sizes) <= local_sky.WORK_SIDE
    after = luma(result)
    before = big.astype(np.float32) / 65535 @ np.array([0.114, 0.587, 0.299], np.float32)
    top = HORIZON * 4
    assert after[top // 4 : top // 2].mean() < before[top // 4 : top // 2].mean() * 0.95
    assert np.abs(after[top + 60 :] - before[top + 60 :]).max() < 0.03  # ground untouched
    assert after.shape == before.shape

"""The `denoise` option of `basic`: NLM (default), the AI raw models, or none."""

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab.tools import develop_basic
from nightlab.tools.develop_basic import BasicDevelop, DecodedRaw, decode_raw_ai
from nightlab.tools.imageio import read_image
from tests.conftest import gradient_bgr, make_source_jpeg
from tests.onnx_fakes import install_sessions
from tests.raw_fakes import linear_model, make_cfa, smoothing_model

NIND_BAYER = "rawdenoise-nind/model_bayer.onnx"
NIND_LINEAR = "rawdenoise-nind/model_linear.onnx"
OKEINLA_BAYER = "rawdenoise-okeinla/model_bayer.onnx"


class FakeRaw:
    """An open rawpy file: metadata for the sensor and a postprocess that records the CFA."""

    def __init__(self, colors: Any, cfa: Any, desc: bytes = b"RGBG") -> None:
        height, width = cfa.shape
        self.sizes = types.SimpleNamespace(
            width=width, height=height, raw_width=width, raw_height=height, flip=0,
            crop_left_margin=0, crop_top_margin=0, crop_width=width, crop_height=height,
        )  # fmt: skip
        self.raw_colors_visible = colors
        self.color_desc = desc
        self.black_level_per_channel = [510, 512, 516, 514]
        self.white_level = 16383
        self.raw_image_visible = cfa.copy()
        self.seen_cfa: Any = None
        self.output = np.full((height, width, 3), 20000, dtype=np.uint16)

    def __enter__(self) -> "FakeRaw":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def postprocess(self, **kwargs: Any) -> Any:
        self.seen_cfa = self.raw_image_visible.copy()
        return self.output


def install_raw(monkeypatch: pytest.MonkeyPatch, raw: FakeRaw) -> None:
    module = types.ModuleType("rawpy")
    module.imread = lambda path: raw  # type: ignore[attr-defined]
    module.ColorSpace = types.SimpleNamespace(sRGB="SRGB")  # type: ignore[attr-defined]
    module.HighlightMode = types.SimpleNamespace(Blend="BLEND")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rawpy", module)


def bayer_raw(height: int = 60, width: int = 70, noise: float = 0.05) -> FakeRaw:
    cfa = make_cfa(height, width, name="RGGB", noise=noise, black=(510.0, 512.0, 516.0, 514.0))
    colors = np.tile(np.array([[0, 1], [3, 2]], dtype=np.uint8), (height // 2, width // 2))
    return FakeRaw(colors, cfa)


def xtrans_raw() -> FakeRaw:
    colors = (np.arange(36).reshape(6, 6) % 3).astype(np.uint8)
    return FakeRaw(np.tile(colors, (10, 10)), np.full((60, 60), 3000, dtype=np.uint16))


# ----------------------------------------------------------------------- options
def test_default_is_the_builtin_denoise() -> None:
    tool = BasicDevelop()
    assert tool.validate_options({}) == []
    assert tool.requirements_for({}) == {"packages": ("lensfunpy",)}
    assert tool.requirements_for({"denoise": "nlm"}) == {"packages": ("lensfunpy",)}
    assert tool.requirements_for({"denoise": "none", "lens_correction": False}) == {}


def test_ai_models_declare_the_package_and_the_model() -> None:
    tool = BasicDevelop()
    assert tool.requirements_for({"denoise": "nind"}) == {
        "packages": ("lensfunpy", "onnxruntime"),
        "models": ("rawdenoise-nind",),
    }
    assert tool.requirements_for({"denoise": "okeinla", "lens_correction": False}) == {
        "packages": ("onnxruntime",),
        "models": ("rawdenoise-okeinla",),
    }


@pytest.mark.parametrize("value", ["nlm", "nind", "okeinla", "none"])
def test_denoise_values(value: str) -> None:
    assert BasicDevelop().validate_options({"denoise": value}) == []


@pytest.mark.parametrize(
    "options, message",
    [
        ({"denoise": "magic"}, "denoise must be one of"),
        ({"denoise": 3}, "denoise must be one of"),
        ({"denoise_strength": 1.5}, "denoise_strength"),
        ({"denoise_strength": -0.1}, "denoise_strength"),
        ({"denoise_strength": True}, "denoise_strength"),
        ({"denoise_strength": "high"}, "denoise_strength"),
        ({"denoise_strength": {"abc": 0.5}}, "denoise_strength"),
        ({"denoise_strength": {"800": 2}}, "denoise_strength"),
        ({"denoise_strength": {}}, "denoise_strength"),
    ],
)
def test_denoise_option_validation(options: dict[str, Any], message: str) -> None:
    assert any(message in e for e in BasicDevelop().validate_options(options))


def test_strength_can_be_a_number_or_an_iso_table() -> None:
    tool = BasicDevelop()
    assert tool.validate_options({"denoise": "nind", "denoise_strength": 0.5}) == []
    assert tool.validate_options({"denoise_strength": {"1600": 1.0, "6400": 0.6}}) == []


# --------------------------------------------------------------------- decoding
def test_bayer_sensor_is_denoised_before_demosaicing(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = bayer_raw()
    original = raw.raw_image_visible.copy()
    install_raw(monkeypatch, raw)
    install_sessions(monkeypatch, {NIND_BAYER: smoothing_model()})
    decoded = decode_raw_ai(Path("A.ARW"), "nind", 1.0)
    assert raw.seen_cfa is not None and not np.array_equal(raw.seen_cfa, original)
    clean = make_cfa(60, 70, name="RGGB", noise=0.0, black=(510.0, 512.0, 516.0, 514.0))
    assert (
        np.abs(raw.seen_cfa.astype(float) - clean).mean()
        < np.abs(original.astype(float) - clean).mean()
    )
    assert decoded.applied == {"model": "nind", "variant": "bayer", "strength": 1.0}
    assert decoded.image.shape == (60, 70, 3) and decoded.image.dtype == np.float32
    assert decoded.hint is None and decoded.fallback is False


def test_strength_zero_leaves_the_raw_data_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = bayer_raw()
    original = raw.raw_image_visible.copy()
    install_raw(monkeypatch, raw)
    install_sessions(monkeypatch, {OKEINLA_BAYER: smoothing_model()})
    decode_raw_ai(Path("A.ARW"), "okeinla", 0.0)
    assert np.array_equal(raw.seen_cfa, original)


def test_non_bayer_sensor_uses_the_linear_variant(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = xtrans_raw()
    install_raw(monkeypatch, raw)
    seen: list[Any] = []

    def compute(feeds: Any) -> list[Any]:
        seen.append(feeds["input"].shape)
        return [feeds["input"]]

    session = linear_model()
    session._compute = compute  # type: ignore[attr-defined]
    install_sessions(monkeypatch, {NIND_LINEAR: session})
    decoded = decode_raw_ai(Path("X.RAF"), "nind", 0.7)
    assert seen and seen[0] == (1, 3, 512, 512)
    assert decoded.applied == {"model": "nind", "variant": "linear", "strength": 0.7}
    assert raw.seen_cfa is not None and np.array_equal(raw.seen_cfa, raw.raw_image_visible)


def test_okeinla_on_a_non_bayer_sensor_falls_back_and_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_raw(monkeypatch, xtrans_raw())
    decoded = decode_raw_ai(Path("X.RAF"), "okeinla", 1.0)
    assert decoded.fallback is True
    assert decoded.hint is not None and "Bayer" in decoded.hint and "okeinla" in decoded.hint
    assert decoded.applied["variant"] == "none"


# ------------------------------------------------------------------------- the tool
def make_inputs(tmp_path: Path, iso: int | None) -> tuple[Path, Path]:
    raw = tmp_path / "A.ARW"
    raw.write_bytes(b"x")
    return raw, make_source_jpeg(tmp_path / "A.JPG", iso=iso)


@pytest.fixture
def spies(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"nlm": [], "plain": [], "ai": []}
    lin = gradient_bgr(40, 60) * 0.3

    def plain(path: Path) -> Any:
        state["plain"].append(path)
        return lin

    def ai(path: Path, model: str, strength: float) -> DecodedRaw:
        state["ai"].append((model, strength))
        return DecodedRaw(lin, {"model": model, "variant": "bayer", "strength": strength})

    monkeypatch.setattr(develop_basic, "decode_raw", plain)
    monkeypatch.setattr(develop_basic, "decode_raw_ai", ai)
    real = develop_basic.denoise_u16
    monkeypatch.setattr(
        develop_basic, "denoise_u16", lambda img, h: state["nlm"].append(h) or real(img, h)
    )
    return state


def run_basic(tmp_path: Path, ctx_factory: Any, options: dict[str, Any], iso: int | None) -> Any:
    raw, jpeg = make_inputs(tmp_path, iso)
    ctx = ctx_factory(options, [jpeg], "raw")
    out_dir = tmp_path / "out"
    out_dir.mkdir(exist_ok=True)
    output = BasicDevelop().run(raw, out_dir, ctx)
    return output, ctx


def test_default_keeps_the_builtin_denoise(
    tmp_path: Path, spies: dict[str, Any], ctx_factory: Any
) -> None:
    _, ctx = run_basic(tmp_path, ctx_factory, {}, iso=6400)
    assert spies["plain"] and spies["ai"] == [] and spies["nlm"] == [8]
    assert ctx.applied["denoise"] == {"model": "nlm", "h": 8}


def test_nlm_at_low_iso_applies_nothing(
    tmp_path: Path, spies: dict[str, Any], ctx_factory: Any
) -> None:
    _, ctx = run_basic(tmp_path, ctx_factory, {}, iso=100)
    assert spies["nlm"] == [] and ctx.applied["denoise"] == {"model": "nlm", "h": 0}


def test_none_switches_denoise_off(tmp_path: Path, spies: dict[str, Any], ctx_factory: Any) -> None:
    _, ctx = run_basic(tmp_path, ctx_factory, {"denoise": "none"}, iso=6400)
    assert spies["nlm"] == [] and spies["ai"] == [] and ctx.applied["denoise"] == {"model": "none"}


def test_ai_model_replaces_the_builtin_denoise(
    tmp_path: Path, spies: dict[str, Any], ctx_factory: Any
) -> None:
    output, ctx = run_basic(tmp_path, ctx_factory, {"denoise": "nind"}, iso=6400)
    assert spies["ai"] == [("nind", 0.9)]  # the default strength at ISO 6400
    assert spies["nlm"] == [] and spies["plain"] == []
    assert ctx.applied["denoise"] == {"model": "nind", "variant": "bayer", "strength": 0.9}
    assert read_image(output).dtype == np.uint16


@pytest.mark.parametrize(
    "option, iso, expected",
    [
        (0.5, 6400, 0.5),
        (None, 100, 1.0),
        (None, 25600, 0.7),
        ({"1600": 1.0, "6400": 0.6}, 3200, 0.6),
    ],
)
def test_strength_resolution(
    tmp_path: Path,
    spies: dict[str, Any],
    ctx_factory: Any,
    option: Any,
    iso: int,
    expected: float,
) -> None:
    options: dict[str, Any] = {"denoise": "okeinla"}
    if option is not None:
        options["denoise_strength"] = option
    run_basic(tmp_path, ctx_factory, options, iso=iso)
    assert spies["ai"] == [("okeinla", expected)]


def test_unknown_iso_gives_full_strength(
    tmp_path: Path, spies: dict[str, Any], ctx_factory: Any
) -> None:
    run_basic(tmp_path, ctx_factory, {"denoise": "nind"}, iso=None)
    assert spies["ai"] == [("nind", 1.0)]


def test_a_fallback_uses_the_builtin_denoise_and_reports_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spies: dict[str, Any], ctx_factory: Any
) -> None:
    lin = gradient_bgr(40, 60) * 0.3
    monkeypatch.setattr(
        develop_basic,
        "decode_raw_ai",
        lambda path, model, strength: DecodedRaw(
            lin,
            {"model": model, "variant": "none", "strength": strength},
            "okeinla needs Bayer",
            True,
        ),
    )
    _, ctx = run_basic(tmp_path, ctx_factory, {"denoise": "okeinla"}, iso=6400)
    assert spies["nlm"] == [8]
    assert "okeinla needs Bayer" in ctx.hints
    assert (
        ctx.applied["denoise"]["model"] == "nlm"
        and ctx.applied["denoise"]["fallback_from"] == "okeinla"
    )


def test_a_model_that_returns_garbage_falls_back_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spies: dict[str, Any], ctx_factory: Any
) -> None:
    from nightlab.tools.rawdenoise import ModelOutputError

    def broken(path: Path, model: str, strength: float) -> DecodedRaw:
        raise ModelOutputError("the denoise model returned values that are not finite")

    monkeypatch.setattr(develop_basic, "decode_raw_ai", broken)
    _, ctx = run_basic(tmp_path, ctx_factory, {"denoise": "nind"}, iso=6400)
    assert spies["plain"] and spies["nlm"] == [8]
    assert any("not finite" in h and "built-in" in h for h in ctx.hints)
    assert ctx.applied["denoise"]["fallback_from"] == "nind"


@pytest.mark.parametrize("mode", ["nlm", "none"])
def test_strength_without_an_ai_model_gives_a_hint(
    tmp_path: Path, spies: dict[str, Any], ctx_factory: Any, mode: str
) -> None:
    _, ctx = run_basic(tmp_path, ctx_factory, {"denoise": mode, "denoise_strength": 0.5}, iso=100)
    assert any("denoise_strength" in h for h in ctx.hints)
    _, quiet = run_basic(tmp_path, ctx_factory, {"denoise": mode}, iso=100)
    assert not any("denoise_strength" in h for h in quiet.hints)

"""Session helper around onnxruntime (CPU only)."""

import builtins
from pathlib import Path
from typing import Any

import pytest

from nightlab import onnx_runtime
from nightlab.models import ModelError
from tests.onnx_fakes import FakeSession, install_sessions


def test_sessions_are_created_once_per_model(monkeypatch: pytest.MonkeyPatch) -> None:
    session = FakeSession(lambda feeds: [])
    install_sessions(monkeypatch, {"m1": session})
    created: list[Path] = []
    original = onnx_runtime._create_session
    monkeypatch.setattr(
        onnx_runtime, "_create_session", lambda path: created.append(path) or original(path)
    )
    assert onnx_runtime.get_session("m1") is session
    assert onnx_runtime.get_session("m1") is session
    assert len(created) == 1


def test_clear_sessions_forgets_them(monkeypatch: pytest.MonkeyPatch) -> None:
    install_sessions(monkeypatch, {"m1": FakeSession(lambda feeds: [])})
    first = onnx_runtime.get_session("m1")
    install_sessions(monkeypatch, {"m1": FakeSession(lambda feeds: [])})
    assert onnx_runtime.get_session("m1") is not first


def test_default_factory_uses_cpu_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class FakeOrt:
        class SessionOptions:
            intra_op_num_threads = 0

        class InferenceSession:
            def __init__(self, path: str, options: Any, providers: list[str]) -> None:
                seen.update(path=path, providers=providers, threads=options.intra_op_num_threads)

    import sys

    monkeypatch.setitem(sys.modules, "onnxruntime", FakeOrt)
    onnx_runtime._create_session(Path("/some/model.onnx"))
    assert seen["providers"] == ["CPUExecutionProvider"]
    assert seen["path"] == "/some/model.onnx" and seen["threads"] >= 1


def test_missing_package_gives_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def refuse(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "onnxruntime":
            raise ImportError("No module named 'onnxruntime'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(ModelError, match=r"uv sync --extra ai"):
        onnx_runtime._create_session(Path("/some/model.onnx"))


def test_a_package_that_fails_to_import_says_so_with_the_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def broken(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "onnxruntime":
            raise ImportError("libgomp.so.1: cannot open shared object file")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken)
    with pytest.raises(ModelError, match="could not be imported") as caught:
        onnx_runtime._create_session(Path("/some/model.onnx"))
    assert "libgomp.so.1: cannot open shared object file" in str(caught.value)
    assert "is not installed" not in str(caught.value)


@pytest.mark.parametrize(
    ("model", "input_shape", "output_shapes"),
    [
        ("face-landmarks", (1, 128, 128, 3), [(1, 1, 1, 1434)]),  # wrong input size
        ("face-landmarks", (1, 256, 256, 3), [(1, 1, 1, 936)]),  # wrong number of landmarks
        ("face-blendshapes", (1, 146, 3), [(52,)]),
        ("face-blendshapes", (1, 146, 2), [(30,)]),
        ("nima-mobilenet", (1, 3, 224, 224), [(1, 10)]),  # channels first
        ("nima-mobilenet", (1, 224, 224, 3), [(1, 5)]),
        ("segformer-b0-ade", (1, 512, 512, 3), [(1, 150, 128, 128)]),
        ("segformer-b0-ade", (1, 3, 512, 512), [(1, 19, 128, 128)]),
    ],
)
def test_wrong_model_layout_fails_once_with_a_clear_message(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    input_shape: tuple[int, ...],
    output_shapes: list[tuple[int, ...]],
) -> None:
    session = FakeSession(lambda feeds: [], "in", input_shape, output_shapes)
    install_sessions(monkeypatch, {model: session})
    with pytest.raises(ModelError, match=f"{model}.*unexpected layout"):
        onnx_runtime.get_session(model)
    assert not onnx_runtime._SESSIONS  # a rejected session is not cached


def test_dynamic_dimensions_are_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    session = FakeSession(
        lambda feeds: [],
        "pixel_values",
        ("batch_size", 3, "height", "width"),
        [("batch_size", 150, "height", "width")],
    )
    install_sessions(monkeypatch, {"segformer-b0-ade": session})
    assert onnx_runtime.get_session("segformer-b0-ade") is session


def test_models_without_known_layout_are_not_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    session = FakeSession(lambda feeds: [], "in", (7, 7))
    install_sessions(monkeypatch, {"some-plugin-model": session})
    assert onnx_runtime.get_session("some-plugin-model") is session


def test_members_of_an_archive_model_have_their_own_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder = FakeSession(lambda feeds: [], input_shape=(1, 3, 1024, 1024))
    decoder = FakeSession(lambda feeds: [], input_shape=(1, 256, 64, 64))
    install_sessions(monkeypatch, {"sam/encoder.onnx": encoder, "sam/decoder.onnx": decoder})
    assert onnx_runtime.get_session("sam", "encoder.onnx") is encoder
    assert onnx_runtime.get_session("sam", "decoder.onnx") is decoder
    assert onnx_runtime.get_session("sam", "encoder.onnx") is encoder


def test_member_layouts_are_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    good = FakeSession(
        lambda feeds: [], input_shape=(1, 4, 512, 512), output_shapes=[(1, 3, 1024, 1024)]
    )
    install_sessions(monkeypatch, {"rawdenoise-nind/model_bayer.onnx": good})
    assert onnx_runtime.get_session("rawdenoise-nind", "model_bayer.onnx") is good
    bad = FakeSession(
        lambda feeds: [], input_shape=(1, 3, 512, 512), output_shapes=[(1, 3, 1024, 1024)]
    )
    install_sessions(monkeypatch, {"rawdenoise-nind/model_bayer.onnx": bad})
    with pytest.raises(ModelError, match="unexpected layout"):
        onnx_runtime.get_session("rawdenoise-nind", "model_bayer.onnx")


@pytest.mark.parametrize(
    "key",
    [
        "rawdenoise-nind/model_bayer.onnx",
        "rawdenoise-nind/model_linear.onnx",
        "rawdenoise-okeinla/model_bayer.onnx",
        "denoise-nafnet/model.onnx",
        "sam21-small/encoder.onnx",
        "sam21-small/decoder.onnx",
    ],
)
def test_layouts_of_the_heavy_models_are_known(key: str) -> None:
    assert key in onnx_runtime.LAYOUTS


class NoInputs(FakeSession):
    def get_inputs(self) -> list[Any]:
        return []


@pytest.mark.parametrize(
    "model, session",
    [
        ("face-landmarks", FakeSession(lambda f: [], "in", (1, 256, 256, 3), [(1, 1, 1, 1434)])),
        ("nima-mobilenet", NoInputs(lambda f: [], "in", (1, 224, 224, 3), [(1, 10)])),
        ("nima-mobilenet", FakeSession(lambda f: [], "in", (1, 224, 224, 3), [])),
    ],
    ids=["an output missing", "no input", "no outputs"],
)
def test_missing_outputs_or_inputs_fail_the_layout_check(
    monkeypatch: pytest.MonkeyPatch, model: str, session: FakeSession
) -> None:
    install_sessions(monkeypatch, {model: session})
    with pytest.raises(ModelError, match=f"{model}.*unexpected layout"):
        onnx_runtime.get_session(model)
    assert not onnx_runtime._SESSIONS

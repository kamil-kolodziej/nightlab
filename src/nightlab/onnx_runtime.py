"""ONNX Runtime sessions on the CPU, created once per model and process."""

import os
from pathlib import Path
from typing import Any

from nightlab.models import ModelError, require_model

_SESSIONS: dict[str, Any] = {}

#: Expected (inputs, outputs) shapes of the built-in models; `None` matches any size.
#: The first input and the listed outputs are checked; more inputs or outputs are allowed.
_N = None
LAYOUTS: dict[
    str, tuple[tuple[tuple[int | None, ...], ...], tuple[tuple[int | None, ...], ...]]
] = {
    "face-landmarks": (((_N, 256, 256, 3),), ((_N, 1, 1, 1434), (_N, 1, 1, 1))),
    "face-blendshapes": (((1, 146, 2),), ((52,),)),
    "segformer-b0-ade": (((_N, 3, _N, _N),), ((_N, 150, _N, _N),)),
    "nima-mobilenet": (((_N, 224, 224, 3),), ((_N, 10),)),
    # members of archive models are keyed `<model>/<file>`
    "rawdenoise-nind/model_bayer.onnx": (((_N, 4, 512, 512),), ((_N, 3, 1024, 1024),)),
    "rawdenoise-nind/model_linear.onnx": (((_N, 3, 512, 512),), ((_N, 3, 512, 512),)),
    "rawdenoise-okeinla/model_bayer.onnx": (((_N, 4, 512, 512),), ((_N, 3, 1024, 1024),)),
    "denoise-nafnet/model.onnx": (((_N, 3, 768, 768),), ((_N, 3, 768, 768),)),
    "sam21-small/encoder.onnx": (
        ((_N, 3, 1024, 1024),),
        ((_N, 32, 256, 256), (_N, 64, 128, 128), (_N, 256, 64, 64)),
    ),
    "sam21-small/decoder.onnx": (((_N, 256, 64, 64),), ((_N, _N, 256, 256),)),
}


def _fits(actual: Any, expected: tuple[int | None, ...]) -> bool:
    """Does a session's (possibly symbolic) shape match? Symbolic dimensions match anything."""
    shape = list(actual)
    if len(shape) != len(expected):
        return False
    return all(
        want is None or not isinstance(have, int) or have == want
        for have, want in zip(shape, expected, strict=True)
    )


def check_layout(model_name: str, session: Any) -> None:
    """Fail fast if a built-in model has a different input/output layout than the code expects."""
    layout = LAYOUTS.get(model_name)
    if layout is None:
        return
    inputs, outputs = layout
    problems = []
    declared_inputs = session.get_inputs()
    if not declared_inputs:
        problems.append(f"no input, expected {list(inputs[0])}")
    elif not _fits(declared_inputs[0].shape, inputs[0]):
        problems.append(f"input {list(declared_inputs[0].shape)}, expected {list(inputs[0])}")
    declared_outputs = session.get_outputs() if hasattr(session, "get_outputs") else []
    if len(declared_outputs) < len(outputs):
        problems.append(f"{len(declared_outputs)} outputs, expected at least {len(outputs)}")
    for index, want in enumerate(outputs[: len(declared_outputs)]):
        if not _fits(declared_outputs[index].shape, want):
            problems.append(
                f"output {index} {list(declared_outputs[index].shape)}, expected {list(want)}"
            )
    if problems:
        raise ModelError(
            f"model {model_name!r} has an unexpected layout ({'; '.join(problems)}); "
            "the cached file is not the model nightlab was written for"
        )


def _create_session(path: Path) -> Any:
    """A CPU-only inference session for the model file at `path`."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ModelError(
            f"the Python package 'onnxruntime' could not be imported ({exc}); "
            "if it is missing, install it with: uv sync --extra ai   "
            'or: pip install "nightlab[ai]"'
        ) from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, (os.cpu_count() or 1))
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def get_session(model_name: str, member: str | None = None) -> Any:
    """The session of a catalogue model (of one `member` file of an archive model); the model
    must already be downloaded."""
    key = f"{model_name}/{member}" if member else model_name
    session = _SESSIONS.get(key)
    if session is None:
        session = _create_session(require_model(model_name, member))
        check_layout(key, session)
        _SESSIONS[key] = session
    return session


def clear_sessions() -> None:
    """Forget all sessions (used by tests)."""
    _SESSIONS.clear()

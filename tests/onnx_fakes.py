"""Fake onnxruntime sessions and a fake face detector for tests (no model files needed)."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab import faces, onnx_runtime

Feeds = Mapping[str, Any]


class _Meta:
    def __init__(self, name: str, shape: Sequence[Any]) -> None:
        self.name = name
        self.shape = list(shape)


class FakeSession:
    """Mimics `onnxruntime.InferenceSession`: records the feeds, returns computed outputs."""

    def __init__(
        self,
        compute: Callable[[Feeds], list[Any]],
        input_name: str = "input",
        input_shape: Sequence[Any] = (1, 3, 8, 8),
        output_shapes: Sequence[Sequence[Any]] = (),
    ) -> None:
        self._compute = compute
        self._inputs = [_Meta(input_name, input_shape)]
        self._outputs = [_Meta(f"out{i}", shape) for i, shape in enumerate(output_shapes)]
        self.calls: list[Feeds] = []

    def get_inputs(self) -> list[_Meta]:
        return self._inputs

    def get_outputs(self) -> list[_Meta]:
        return self._outputs

    def run(self, output_names: Any, feeds: Feeds) -> list[Any]:
        self.calls.append(dict(feeds))
        return self._compute(feeds)


def install_sessions(monkeypatch: pytest.MonkeyPatch, sessions: Mapping[str, Any]) -> None:
    """Make `onnx_runtime.get_session(name)` return the fake session registered under `name`."""

    def fake_require(name: str, member: str | None = None) -> Path:
        key = f"{name}/{member}" if member else name
        if key not in sessions:
            raise KeyError(f"no fake session for model {key!r}")
        return Path(f"/fake-models/{name}/{member or 'model.onnx'}")

    def fake_create(path: Path) -> Any:
        member_key = f"{path.parent.name}/{path.name}"
        return sessions[member_key] if member_key in sessions else sessions[path.parent.name]

    onnx_runtime.clear_sessions()
    monkeypatch.setattr(onnx_runtime, "require_model", fake_require)
    monkeypatch.setattr(onnx_runtime, "_create_session", fake_create)


class FakeDetector:
    """Mimics `cv2.FaceDetectorYN`: returns the rows produced by `rows(image)`."""

    def __init__(self, rows: Callable[[Any], list[list[float]]]) -> None:
        self._rows = rows
        self.sizes: list[tuple[int, int]] = []
        self.calls = 0
        self.input_size = (0, 0)

    def setInputSize(self, size: tuple[int, int]) -> None:
        self.input_size = size
        self.sizes.append(size)

    def detect(self, image: Any) -> tuple[int, Any]:
        self.calls += 1
        assert (image.shape[1], image.shape[0]) == self.input_size
        found = self._rows(image)
        return 1, (np.array(found, dtype=np.float32) if found else None)


def yunet_row(x: float, y: float, w: float, h: float, score: float = 0.9) -> list[float]:
    """One detector row: box, five landmarks (eyes, nose, mouth corners), score."""
    eye_y, mouth_y = y + 0.4 * h, y + 0.8 * h
    return [
        x, y, w, h,
        x + 0.3 * w, eye_y, x + 0.7 * w, eye_y,
        x + 0.5 * w, y + 0.6 * h,
        x + 0.35 * w, mouth_y, x + 0.65 * w, mouth_y,
        score,
    ]  # fmt: skip


def install_detector(
    monkeypatch: pytest.MonkeyPatch, rows: Callable[[Any], list[list[float]]]
) -> FakeDetector:
    """Make `faces.detect` use a fake YuNet detector."""
    detector = FakeDetector(rows)
    faces.clear_cache()
    monkeypatch.setattr(faces, "require_model", lambda name: Path("/fake-models/yunet/yunet.onnx"))
    monkeypatch.setattr(faces, "_create_detector", lambda path, threshold: detector)
    return detector

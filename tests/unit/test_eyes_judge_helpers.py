"""Shared fake for tests of the `eyes` judge."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from nightlab import face_mesh
from tests.onnx_fakes import FakeSession


def blend_for(results: Sequence[tuple[float, float]]) -> FakeSession:
    """A blendshape model that answers call after call from `results` (left, right blink)."""
    queue = list(results)

    def compute(feeds: Any) -> list[Any]:
        left, right = queue.pop(0)
        shapes = np.zeros(52, dtype=np.float32)
        shapes[face_mesh.EYE_BLINK_LEFT], shapes[face_mesh.EYE_BLINK_RIGHT] = left, right
        return [shapes]

    return FakeSession(compute, "points", (1, 146, 2), [(52,)])

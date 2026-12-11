"""Shared fake for tests of the `eyes` judge."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from nightlab import face_mesh
from tests.onnx_fakes import FakeSession


def blend_for(results: Sequence[tuple[float, ...]]) -> FakeSession:
    """A blendshape model that answers call after call from `results`.

    Every result is (left blink, right blink) and, at will, the laughs: (jaw open, smile).
    """
    queue = list(results)

    def compute(feeds: Any) -> list[Any]:
        result = queue.pop(0)
        left, right = result[0], result[1]
        shapes = np.zeros(52, dtype=np.float32)
        shapes[face_mesh.EYE_BLINK_LEFT], shapes[face_mesh.EYE_BLINK_RIGHT] = left, right
        if len(result) > 2:
            jaw, smile = result[2], result[3]
            shapes[face_mesh.JAW_OPEN] = jaw
            shapes[face_mesh.MOUTH_SMILE_LEFT] = smile
            shapes[face_mesh.MOUTH_SMILE_RIGHT] = smile
        return [shapes]

    return FakeSession(compute, "points", (1, 146, 2))

"""Tests with the real ONNX models (optional).

They run only when the models are downloaded (`nightlab models download yunet
face-landmarks face-blendshapes`); the rest of the suite uses fakes. They check that the
models really work the way nightlab uses them: the face detector, the face landmark model
and the blendshape model. The photos of the owner are not needed for that.
"""

from typing import Any

import numpy as np
import pytest

from nightlab import face_mesh, faces
from nightlab.models import is_cached, load_catalogue
from nightlab.onnx_runtime import get_session
from nightlab.plugin import JudgeInput, ToolContext
from nightlab.tools.judge_eyes import EyesJudge

MODELS = ("yunet", "face-landmarks", "face-blendshapes")


def _models_ready() -> bool:
    catalogue = load_catalogue()
    return all(name in catalogue and is_cached(catalogue[name]) for name in MODELS)


pytestmark = pytest.mark.skipif(not _models_ready(), reason="the face models are not downloaded")


def noise(height: int = 200, width: int = 160, seed: int = 3) -> np.ndarray:  # type: ignore[type-arg]
    """A picture without a face."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (height, width, 3), dtype=np.uint8)


def test_the_face_detector_runs_and_finds_no_face_in_the_noise() -> None:
    found = faces.detect(noise())
    assert found == []


def test_the_landmark_model_answers_with_the_points_of_a_face() -> None:
    session = get_session(face_mesh.LANDMARKS_MODEL)
    crop = np.zeros((1, face_mesh.CROP_SIZE, face_mesh.CROP_SIZE, 3), np.float32)
    outputs = session.run(None, {session.get_inputs()[0].name: crop})
    points = np.asarray(outputs[0], dtype=np.float32).reshape(-1, 3)
    assert points.shape == (478, 3)


def test_the_blendshape_model_answers_with_52_scores() -> None:
    """The model answers with the scores of the 52 blendshapes for the points it is given."""
    landmarks = get_session(face_mesh.LANDMARKS_MODEL)
    crop = np.zeros((1, face_mesh.CROP_SIZE, face_mesh.CROP_SIZE, 3), np.float32)
    outputs = landmarks.run(None, {landmarks.get_inputs()[0].name: crop})
    points = np.asarray(outputs[0], dtype=np.float32).reshape(478, 3)
    subset = points[list(face_mesh.BLENDSHAPE_POINTS), :2][None].astype(np.float32)
    session = get_session(face_mesh.BLENDSHAPES_MODEL)
    shapes = session.run(None, {session.get_inputs()[0].name: subset})
    values = np.asarray(shapes[0], dtype=np.float32).reshape(-1)
    assert values.shape == (52,)
    assert np.all(np.isfinite(values))


def test_there_is_no_face_in_a_picture_without_one() -> None:
    from nightlab.faces import Face

    face = Face(40, 40, 80, 80, 0.9, ((60, 60), (100, 60), (80, 90), (60, 110), (100, 110)))
    assert face_mesh.face_expression(noise(), face) is None


def test_the_eyes_judge_keeps_a_photo_without_a_face(tmp_path: Any) -> None:

    import cv2

    path = tmp_path / "noise.jpg"
    cv2.imwrite(str(path), noise())
    photo = JudgeInput("noise", path, "jpeg", [path], {})
    verdict = EyesJudge().judge(photo, ToolContext(photo_id="noise", step="cull"))
    assert verdict.keep and "eyes_open" not in verdict.scores

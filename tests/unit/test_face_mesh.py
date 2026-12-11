"""Blink scores from the face-landmark and blendshape models (sessions mocked)."""

from typing import Any

import numpy as np
import pytest

from nightlab import face_mesh
from nightlab.faces import Face
from tests.onnx_fakes import FakeSession, install_sessions

SIZE = face_mesh.CROP_SIZE


def face_at(
    x: float = 100, y: float = 100, w: float = 100, h: float = 100, tilt: float = 0
) -> Face:
    """A face whose eye landmarks are tilted by `tilt` pixels (left eye lower)."""
    eyes = ((x + 0.3 * w, y + 0.4 * h), (x + 0.7 * w, y + 0.4 * h + tilt))
    rest = ((x + 0.5 * w, y + 0.6 * h), (x + 0.35 * w, y + 0.8 * h), (x + 0.65 * w, y + 0.8 * h))
    return Face(x, y, w, h, 0.9, (*eyes, *rest))


def landmark_session(presence: float = 5.0, record: list[Any] | None = None) -> FakeSession:
    def compute(feeds: Any) -> list[Any]:
        if record is not None:
            record.append(next(iter(feeds.values())))
        points = np.zeros((1, 1, 1, 478 * 3), dtype=np.float32)
        points[..., 0::3] = np.arange(478)  # x = landmark index
        points[..., 1::3] = 2 * np.arange(478)  # y = twice the index
        return [points, np.full((1, 1, 1, 1), presence, np.float32), np.zeros((1, 1), np.float32)]

    return FakeSession(compute, "input_12", (1, SIZE, SIZE, 3))


def blend_session(
    left: float,
    right: float,
    record: list[Any] | None = None,
    *,
    jaw: float = 0.0,
    smile: float = 0.0,
) -> FakeSession:
    def compute(feeds: Any) -> list[Any]:
        if record is not None:
            record.append(next(iter(feeds.values())))
        shapes = np.zeros(52, dtype=np.float32)
        shapes[face_mesh.EYE_BLINK_LEFT] = left
        shapes[face_mesh.EYE_BLINK_RIGHT] = right
        shapes[face_mesh.JAW_OPEN] = jaw
        shapes[face_mesh.MOUTH_SMILE_LEFT] = smile
        shapes[face_mesh.MOUTH_SMILE_RIGHT] = smile
        return [shapes]

    return FakeSession(compute, "points", (1, 146, 2))


def image() -> Any:
    return np.full((400, 400, 3), (255, 0, 0), dtype=np.uint8)  # pure blue in BGR


def test_blink_scores_are_read_from_the_blendshapes(monkeypatch: pytest.MonkeyPatch) -> None:
    install_sessions(
        monkeypatch,
        {"face-landmarks": landmark_session(), "face-blendshapes": blend_session(0.8, 0.1)},
    )
    assert face_mesh.blink_scores(image(), face_at()) == pytest.approx((0.8, 0.1))


def test_landmark_model_gets_an_rgb_crop_in_unit_range(monkeypatch: pytest.MonkeyPatch) -> None:
    fed: list[Any] = []
    install_sessions(
        monkeypatch,
        {"face-landmarks": landmark_session(record=fed), "face-blendshapes": blend_session(0, 0)},
    )
    face_mesh.blink_scores(image(), face_at())
    crop = fed[0]
    assert crop.shape == (1, SIZE, SIZE, 3) and crop.dtype == np.float32
    centre = crop[0, SIZE // 2, SIZE // 2]
    assert centre == pytest.approx([0.0, 0.0, 1.0])  # blue is the last channel in RGB


def test_blendshape_model_gets_the_146_subset_points(monkeypatch: pytest.MonkeyPatch) -> None:
    fed: list[Any] = []
    install_sessions(
        monkeypatch,
        {"face-landmarks": landmark_session(), "face-blendshapes": blend_session(0, 0, fed)},
    )
    face_mesh.blink_scores(image(), face_at())
    points = fed[0]
    assert points.shape == (1, 146, 2) and len(face_mesh.BLENDSHAPE_POINTS) == 146
    index = face_mesh.BLENDSHAPE_POINTS[10]
    assert points[0, 10] == pytest.approx([index, 2 * index])


def test_no_face_presence_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    install_sessions(
        monkeypatch,
        {
            "face-landmarks": landmark_session(presence=-4.0),
            "face-blendshapes": blend_session(1, 1),
        },
    )
    assert face_mesh.blink_scores(image(), face_at()) is None


def test_scores_are_clipped_to_unit_range(monkeypatch: pytest.MonkeyPatch) -> None:
    install_sessions(
        monkeypatch,
        {"face-landmarks": landmark_session(), "face-blendshapes": blend_session(1.4, -0.2)},
    )
    assert face_mesh.blink_scores(image(), face_at()) == (1.0, 0.0)


def test_the_expression_has_the_blinks_and_the_laugh(monkeypatch: pytest.MonkeyPatch) -> None:
    install_sessions(
        monkeypatch,
        {
            "face-landmarks": landmark_session(),
            "face-blendshapes": blend_session(0.8, 0.9, jaw=0.7, smile=0.6),
        },
    )
    assert face_mesh.face_expression(image(), face_at()) == pytest.approx((0.8, 0.9, 0.6))


def test_a_laugh_needs_an_open_mouth_and_a_smile(monkeypatch: pytest.MonkeyPatch) -> None:
    """A talking mouth (open, no smile) and a smile without an open mouth are not a laugh."""
    install_sessions(
        monkeypatch,
        {
            "face-landmarks": landmark_session(),
            "face-blendshapes": blend_session(0.8, 0.9, jaw=0.7, smile=0.05),
        },
    )
    assert face_mesh.face_expression(image(), face_at())[2] == pytest.approx(0.05)
    install_sessions(
        monkeypatch,
        {
            "face-landmarks": landmark_session(),
            "face-blendshapes": blend_session(0.8, 0.9, jaw=0.02, smile=0.7),
        },
    )
    assert face_mesh.face_expression(image(), face_at())[2] == pytest.approx(0.02)


def test_no_face_presence_gives_no_expression(monkeypatch: pytest.MonkeyPatch) -> None:
    install_sessions(
        monkeypatch,
        {
            "face-landmarks": landmark_session(presence=-4.0),
            "face-blendshapes": blend_session(1, 1),
        },
    )
    assert face_mesh.face_expression(image(), face_at()) is None


def test_crop_levels_a_tilted_face() -> None:
    face = face_at(tilt=20)
    crop, matrix = face_mesh.face_crop(image(), face)
    assert crop.shape == (SIZE, SIZE, 3)
    (rx, ry), (lx, ly) = (
        matrix @ np.array([*face.landmarks[0], 1.0]),
        matrix @ np.array([*face.landmarks[1], 1.0]),
    )
    assert ly == pytest.approx(ry, abs=0.5) and lx > rx


def test_crop_scales_the_face_to_a_fixed_fraction() -> None:
    small, _ = face_mesh.face_crop(image(), face_at(w=60, h=60))
    big, m_big = face_mesh.face_crop(image(), face_at(w=120, h=120))
    assert small.shape == big.shape
    face = face_at(w=120, h=120)
    left = m_big @ np.array([face.x, face.y, 1.0])
    right = m_big @ np.array([face.x + face.w, face.y, 1.0])
    assert (right[0] - left[0]) == pytest.approx(SIZE / face_mesh.CROP_MARGIN, rel=0.01)

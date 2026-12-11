"""The `blur` judge with face detection (detector mocked)."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

from nightlab import faces
from nightlab.models import ModelError
from nightlab.plugin import JudgeInput, ToolContext
from nightlab.tools import judge_blur
from nightlab.tools.judge_blur import BlurJudge
from tests.onnx_fakes import install_detector, yunet_row

FACE = (400, 300, 160, 160)  # x, y, w, h of the pretend face


def frame(face_sharp: bool, background_sharp: bool = False) -> Any:
    rng = np.random.default_rng(5)
    bands = np.full((800, 1000, 3), 128, dtype=np.uint8)
    x = 0
    while x < 1000:
        band = int(rng.integers(8, 40))
        bands[:, x : x + band] = int(rng.integers(20, 236))
        x += band
    image = bands if background_sharp else cv2.GaussianBlur(bands, (0, 0), 6)
    x, y, w, h = FACE
    if face_sharp:
        image[y : y + h, x : x + w] = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    return image


def save(tmp_path: Path, bgr: Any) -> Path:
    path = tmp_path / "p.jpg"
    Image.fromarray(bgr[:, :, ::-1], "RGB").save(path, format="JPEG", quality=95)
    return path


def judge(path: Path, **options: Any) -> Any:
    photo = JudgeInput(path.stem, path, "jpeg", [], {})
    return BlurJudge().judge(photo, ToolContext(photo_id=path.stem, options=options))


def one_face(monkeypatch: pytest.MonkeyPatch, side: float = FACE[2]) -> Any:
    x, y, w, h = FACE
    return install_detector(monkeypatch, lambda img: [yunet_row(x, y, side, side * h / w)])


def test_sharp_face_in_soft_frame_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(judge_blur, "sharpness_score", lambda image: 10.0)
    path = save(tmp_path, frame(face_sharp=True))
    assert not judge(path, use_faces="no").keep  # without faces the frame looks blurry
    one_face(monkeypatch)
    verdict = judge(path)
    assert verdict.keep
    assert verdict.scores["face_sharpness"] > 500 and verdict.scores["sharpness"] < 50


def test_blurry_face_and_frame_is_rejected_with_both_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(judge_blur, "sharpness_score", lambda image: 10.0)
    one_face(monkeypatch)
    verdict = judge(save(tmp_path, frame(face_sharp=False)))
    assert not verdict.keep
    assert "face sharpness" in verdict.reason and verdict.reason.startswith("blurry (sharpness ")
    assert verdict.scores["face_sharpness"] < 25


def test_sharp_frame_is_kept_whatever_the_face(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(judge_blur, "sharpness_score", lambda image: 200.0)
    one_face(monkeypatch)
    verdict = judge(save(tmp_path, frame(face_sharp=False, background_sharp=True)))
    assert verdict.keep and "face_sharpness" in verdict.scores


def test_no_face_found_behaves_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(judge_blur, "sharpness_score", lambda image: 10.0)
    install_detector(monkeypatch, lambda img: [])
    verdict = judge(save(tmp_path, frame(face_sharp=True)))
    assert not verdict.keep and "face_sharpness" not in verdict.scores
    assert verdict.reason.endswith("< 50)")


def test_tiny_faces_are_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(judge_blur, "sharpness_score", lambda image: 10.0)
    one_face(monkeypatch, side=20)
    verdict = judge(save(tmp_path, frame(face_sharp=True)))
    assert not verdict.keep and "face_sharpness" not in verdict.scores


def test_use_faces_no_never_calls_the_detector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    detector = one_face(monkeypatch)
    judge(save(tmp_path, frame(face_sharp=True)), use_faces="no")
    assert detector.calls == 0


def test_auto_without_the_model_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> Path:
        raise ModelError("not downloaded")

    faces.clear_cache()
    monkeypatch.setattr(faces, "require_model", missing)
    monkeypatch.setattr(judge_blur, "sharpness_score", lambda image: 10.0)
    verdict = judge(save(tmp_path, frame(face_sharp=False)))
    assert not verdict.keep and "face_sharpness" not in verdict.scores


def test_yes_without_the_model_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> Path:
        raise ModelError("not downloaded")

    faces.clear_cache()
    monkeypatch.setattr(faces, "require_model", missing)
    with pytest.raises(ModelError):
        judge(save(tmp_path, frame(face_sharp=False)), use_faces="yes")


def test_face_threshold_option(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(judge_blur, "sharpness_score", lambda image: 10.0)
    one_face(monkeypatch)
    path = save(tmp_path, frame(face_sharp=True))
    assert judge(path).keep
    assert not judge(path, face_threshold=1e9).keep


def test_option_validation() -> None:
    check = BlurJudge().validate_options
    assert check({"use_faces": "auto", "face_threshold": 30}) == []
    assert check({"use_faces": "sometimes"}) and check({"face_threshold": 0})
    assert check({"face_threshold": True})


def test_requirements_follow_use_faces() -> None:
    needs = BlurJudge().requirements_for
    assert needs({"use_faces": "yes"}) == {"models": ("yunet",)}
    assert needs({}) == {} and needs({"use_faces": "no"}) == {}


def test_face_count_is_reported_when_detection_ran(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    one_face(monkeypatch)
    assert judge(save(tmp_path, frame(face_sharp=True))).scores["faces"] == 1
    install_detector(monkeypatch, lambda img: [])
    assert judge(save(tmp_path, frame(face_sharp=True))).scores["faces"] == 0
    assert "faces" not in judge(save(tmp_path, frame(face_sharp=True)), use_faces="no").scores


def test_auto_without_the_model_hints_once_per_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(name: str) -> Path:
        raise ModelError("not downloaded")

    faces.clear_cache()
    monkeypatch.setattr(faces, "require_model", missing)
    monkeypatch.setattr(judge_blur, "_auto_hint_given", False)
    path = save(tmp_path, frame(face_sharp=False, background_sharp=True))
    first = judge(path)
    second = judge(path)
    assert "faces" not in first.scores
    assert len(first.hints) == 1 and "nightlab models download yunet" in first.hints[0]
    assert second.hints == ()

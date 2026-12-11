"""The `eyes` judge (detector and models mocked)."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from nightlab.plugin import JudgeInput, ToolContext
from nightlab.tools.judge_eyes import EyesJudge
from tests.onnx_fakes import FakeSession, install_detector, install_sessions, yunet_row
from tests.unit.test_eyes_judge_helpers import blend_for
from tests.unit.test_face_mesh import landmark_session


def setup(
    monkeypatch: pytest.MonkeyPatch,
    blinks: Sequence[tuple[float, float]],
    boxes: Sequence[float] = (200,),
) -> FakeSession:
    install_detector(
        monkeypatch, lambda img: [yunet_row(50 + 10 * i, 50, s, s) for i, s in enumerate(boxes)]
    )
    blend = blend_for(blinks)
    install_sessions(monkeypatch, {"face-landmarks": landmark_session(), "face-blendshapes": blend})
    return blend


def judge(tmp_path: Path, scores: dict[str, float] | None = None, **options: Any) -> Any:
    path = tmp_path / "e.jpg"
    Image.new("RGB", (800, 600), (120, 100, 90)).save(path, format="JPEG")
    photo = JudgeInput("e", path, "jpeg", [], scores or {})
    return EyesJudge().judge(photo, ToolContext(photo_id="e", options=options))


def test_declaration() -> None:
    tool = EyesJudge()
    assert tool.name == "eyes" and tool.steps == {"cull"} and tool.group is False
    assert tool.requires_packages == ("onnxruntime",)
    assert set(tool.requires_models) == {"yunet", "face-landmarks", "face-blendshapes"}
    assert tool.requires_programs == ()


def test_both_eyes_closed_on_the_largest_face_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup(monkeypatch, [(0.85, 0.9)])
    verdict = judge(tmp_path)
    assert not verdict.keep and verdict.reason.startswith("eyes closed")
    assert verdict.scores["eyes_open"] == pytest.approx(0.1)


def test_one_eye_closed_is_kept_with_a_lower_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup(monkeypatch, [(0.9, 0.1)])
    verdict = judge(tmp_path)
    assert verdict.keep and verdict.scores["eyes_open"] == pytest.approx(0.1)


def test_open_eyes_score_high(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    setup(monkeypatch, [(0.05, 0.1)])
    verdict = judge(tmp_path)
    assert verdict.keep and verdict.scores["eyes_open"] == pytest.approx(0.9)
    assert verdict.hints == ()


def test_smaller_face_with_closed_eyes_only_gives_a_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup(monkeypatch, [(0.1, 0.1), (0.9, 0.9)], boxes=(220, 120))
    verdict = judge(tmp_path)
    assert verdict.keep and verdict.scores["eyes_open"] == pytest.approx(0.9)
    assert len(verdict.hints) == 1 and "closed" in verdict.hints[0]


def test_closed_eyes_of_a_laughing_person_keep_the_photo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner wants to keep such a photo (#15)."""
    setup(monkeypatch, [(0.9, 0.9, 0.8, 0.7)])
    verdict = judge(tmp_path)
    assert verdict.keep and verdict.scores["eyes_open"] == pytest.approx(0.1)
    assert verdict.hints and "laughing" in verdict.hints[0]


def test_closed_eyes_of_a_person_who_is_not_laughing_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup(monkeypatch, [(0.9, 0.9, 0.6, 0.05)])  # an open mouth, but no smile
    verdict = judge(tmp_path)
    assert not verdict.keep and verdict.reason.startswith("eyes closed")


def test_the_laugh_threshold_is_configurable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup(monkeypatch, [(0.9, 0.9, 0.5, 0.5)])  # the laugh score is 0.5
    assert judge(tmp_path, laugh_threshold=0.4).keep
    setup(monkeypatch, [(0.9, 0.9, 0.5, 0.5)])
    assert not judge(tmp_path, laugh_threshold=0.6).keep


def test_closed_eyes_in_a_photo_of_a_group_keep_the_photo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One person with closed eyes does not spoil a photo of many people (#15)."""
    setup(monkeypatch, [(0.9, 0.9), (0.05, 0.1)], boxes=(220, 120))
    verdict = judge(tmp_path)
    assert verdict.keep
    assert any("group" in hint for hint in verdict.hints)


def test_a_group_where_everyone_has_closed_eyes_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup(monkeypatch, [(0.9, 0.9), (0.95, 0.95)], boxes=(220, 120))
    verdict = judge(tmp_path)
    assert not verdict.keep and "group" in verdict.reason


def test_a_group_with_one_face_that_cannot_be_read_keeps_the_photo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only one face could be read: the closed eyes of that face do not reject the photo."""
    install_detector(
        monkeypatch,
        lambda img: [yunet_row(50, 50, 220, 220), yunet_row(400, 50, 120, 120)],
    )
    presence = iter([5.0, -5.0])  # the largest face is found, the smaller one is not
    install_sessions(
        monkeypatch,
        {
            "face-landmarks": FakeSession(
                lambda feeds: [
                    np.zeros((1, 1, 1, 478 * 3), dtype=np.float32),
                    np.full((1, 1, 1, 1), next(presence), np.float32),
                    np.zeros((1, 1)),
                ],
                "input_12",
                (1, 256, 256, 3),
            ),
            "face-blendshapes": blend_for([(0.95, 0.95)]),
        },
    )
    verdict = judge(tmp_path)
    assert verdict.keep
    assert any("group" in hint for hint in verdict.hints)


def test_no_faces_keeps_without_a_score(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install_detector(monkeypatch, lambda img: [])
    install_sessions(
        monkeypatch, {"face-landmarks": landmark_session(), "face-blendshapes": blend_for([])}
    )
    verdict = judge(tmp_path)
    assert verdict.keep and "eyes_open" not in verdict.scores


def test_face_without_landmarks_keeps_without_a_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_detector(monkeypatch, lambda img: [yunet_row(50, 50, 200, 200)])
    install_sessions(
        monkeypatch,
        {"face-landmarks": landmark_session(presence=-5), "face-blendshapes": blend_for([])},
    )
    verdict = judge(tmp_path)
    assert verdict.keep and "eyes_open" not in verdict.scores
    assert verdict.hints and "largest face" in verdict.hints[0]


def test_max_faces_limits_the_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blend = setup(monkeypatch, [(0.1, 0.1), (0.1, 0.1), (0.1, 0.1)], boxes=(220, 180, 140))
    judge(tmp_path, max_faces=2)
    assert len(blend.calls) == 2


def test_tiny_faces_are_not_analysed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blend = setup(monkeypatch, [(0.9, 0.9)], boxes=(20,))
    verdict = judge(tmp_path)
    assert verdict.keep and blend.calls == []


def test_blink_threshold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    setup(monkeypatch, [(0.5, 0.5)])
    assert judge(tmp_path).keep  # default 0.6
    setup(monkeypatch, [(0.5, 0.5)])
    assert not judge(tmp_path, blink_threshold=0.4).keep


def test_strictness_changes_the_default_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup(monkeypatch, [(0.5, 0.5)])
    assert not judge(tmp_path, strictness="high").keep


def test_option_validation() -> None:
    check = EyesJudge().validate_options
    assert check({"max_faces": 3, "blink_threshold": 0.5, "strictness": "medium"}) == []
    assert check({"laugh_threshold": 0.4}) == []
    assert check({"max_faces": 0}) and check({"blink_threshold": 1.5})
    assert check({"laugh_threshold": 0}) and check({"laugh_threshold": 1.5})
    assert check({"strictness": "x"}) and check({"nope": 1}) and check({"max_faces": True})


def test_largest_face_without_landmarks_is_never_replaced_by_a_smaller_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_detector(
        monkeypatch,
        lambda img: [yunet_row(50, 50, 220, 220), yunet_row(400, 50, 120, 120)],
    )
    presence = iter([-5.0, 5.0])  # the largest face: no landmarks; the smaller one: found

    def compute(feeds: Any) -> list[Any]:
        points = np.zeros((1, 1, 1, 478 * 3), dtype=np.float32)
        return [points, np.full((1, 1, 1, 1), next(presence), np.float32), np.zeros((1, 1))]

    install_sessions(
        monkeypatch,
        {
            "face-landmarks": FakeSession(compute, "input_12", (1, 256, 256, 3)),
            "face-blendshapes": blend_for([(0.95, 0.95)]),  # the smaller face has closed eyes
        },
    )
    verdict = judge(tmp_path)
    assert verdict.keep and "eyes_open" not in verdict.scores
    assert verdict.hints and "largest face" in verdict.hints[0]

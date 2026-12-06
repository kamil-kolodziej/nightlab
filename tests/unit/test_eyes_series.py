"""Scores of the `eyes` judge steer which shot of a series is kept (mocked models)."""

from pathlib import Path

import cv2
import pytest

from nightlab.plugin import ToolContext
from nightlab.tools.judge_eyes import EyesJudge
from nightlab.tools.judge_series import SeriesJudge
from tests.onnx_fakes import install_detector, install_sessions, yunet_row
from tests.unit.test_eyes_judge_helpers import blend_for
from tests.unit.test_face_mesh import landmark_session
from tests.unit.test_judge_series import scene, shot, write


def test_open_eyes_beat_sharpness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sharp = write(tmp_path / "S1.jpg", scene("A"), taken="2026:01:02 03:04:05")
    soft = write(
        tmp_path / "S2.jpg", cv2.GaussianBlur(scene("A"), (0, 0), 1.2), taken="2026:01:02 03:04:05"
    )
    install_detector(monkeypatch, lambda img: [yunet_row(250, 150, 250, 250)])
    # S1 is evaluated first (closed on both eyes would reject, so one eye closed), then S2
    install_sessions(
        monkeypatch,
        {
            "face-landmarks": landmark_session(),
            "face-blendshapes": blend_for([(0.9, 0.3), (0.0, 0.0)]),
        },
    )
    eyes = EyesJudge()
    scores = {}
    for path in (sharp, soft):
        photo = shot(path)
        verdict = eyes.judge(photo, ToolContext(photo_id=path.stem))
        assert verdict.keep
        scores[path.stem] = dict(verdict.scores)
    assert scores["S1"]["eyes_open"] < scores["S2"]["eyes_open"]

    shots = [shot(sharp, scores["S1"]), shot(soft, scores["S2"])]
    verdicts = SeriesJudge().judge_group(shots, ToolContext(photo_id=""))
    assert verdicts["S2"].keep and not verdicts["S1"].keep
    assert verdicts["S1"].reason == "series: alternative to S2"

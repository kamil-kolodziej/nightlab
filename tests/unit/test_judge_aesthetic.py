"""The `aesthetic` judge (NIMA, onnxruntime session mocked)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from nightlab.plugin import JudgeInput, ToolContext
from nightlab.tools.judge_aesthetic import AestheticJudge
from tests.onnx_fakes import FakeSession, install_sessions


def distribution(peak: int) -> Any:
    probs = np.full((1, 10), 0.0, dtype=np.float32)
    probs[0, peak - 1] = 1.0
    return probs


def setup(monkeypatch: pytest.MonkeyPatch, peak: int = 7) -> FakeSession:
    session = FakeSession(lambda feeds: [distribution(peak)], "input", (1, 224, 224, 3), [(1, 10)])
    install_sessions(monkeypatch, {"nima-mobilenet": session})
    return session


def judge(tmp_path: Path, **options: Any) -> Any:
    path = tmp_path / "a.jpg"
    Image.new("RGB", (640, 480), (255, 0, 0)).save(path, format="JPEG")
    photo = JudgeInput("a", path, "jpeg", [], {})
    return AestheticJudge().judge(photo, ToolContext(photo_id="a", options=options))


def test_declaration() -> None:
    tool = AestheticJudge()
    assert tool.name == "aesthetic" and tool.steps == {"cull"} and tool.group is False
    assert tool.requires_packages == ("onnxruntime",) and tool.requires_models == (
        "nima-mobilenet",
    )


def test_score_is_the_mean_of_the_distribution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup(monkeypatch, peak=7)
    verdict = judge(tmp_path)
    assert verdict.keep and verdict.scores["aesthetic"] == pytest.approx(7.0)


def test_input_is_rgb_in_minus_one_to_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = setup(monkeypatch)
    judge(tmp_path)
    fed = session.calls[0]["input"]
    assert fed.shape == (1, 224, 224, 3) and fed.dtype == np.float32
    assert fed[0, 100, 100] == pytest.approx([1.0, -1.0, -1.0], abs=0.05)  # red in RGB


def test_never_rejects_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    setup(monkeypatch, peak=1)
    assert judge(tmp_path).keep


def test_reject_below(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    setup(monkeypatch, peak=3)
    verdict = judge(tmp_path, reject_below=4.5)
    assert not verdict.keep and verdict.reason == "low aesthetic score (3.0 < 4.5)"
    assert verdict.scores["aesthetic"] == pytest.approx(3.0)
    setup(monkeypatch, peak=5)
    assert judge(tmp_path, reject_below=4.5).keep


def test_unnormalised_output_is_normalised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = FakeSession(lambda feeds: [distribution(4) * 3], "input", (1, 224, 224, 3), [(1, 10)])
    install_sessions(monkeypatch, {"nima-mobilenet": session})
    assert judge(tmp_path).scores["aesthetic"] == pytest.approx(4.0)


def test_option_validation() -> None:
    check = AestheticJudge().validate_options
    assert check({"reject_below": 4}) == []
    assert check({"reject_below": 0}) and check({"reject_below": 11}) and check({"x": 1})
    assert check({"reject_below": True})

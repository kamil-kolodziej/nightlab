"""The `blur` judge: sharpness score and rejection thresholds."""

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

from nightlab.plugin import JudgeInput, ToolContext
from nightlab.tools import judge_blur
from nightlab.tools.judge_blur import BlurJudge, sharpness_score


def noise_image(width: int = 1000, height: int = 800, seed: int = 0) -> Any:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def save(path: Path, bgr: Any) -> Path:
    Image.fromarray(bgr[:, :, ::-1], "RGB").save(path, format="JPEG", quality=95)
    return path


def judge_file(path: Path, options: dict[str, Any] | None = None) -> Any:
    photo = JudgeInput(path.stem, path, "jpeg", [], {})
    ctx = ToolContext(
        photo_id=path.stem, options=dict(options or {}), logger=logging.getLogger("t")
    )
    return BlurJudge().judge(photo, ctx)


def test_declaration() -> None:
    judge = BlurJudge()
    assert judge.name == "blur" and judge.steps == {"cull"} and judge.group is False
    assert judge.accepts == {"raw", "tiff", "jpeg"}


def test_sharp_pattern_is_kept(tmp_path: Path) -> None:
    verdict = judge_file(save(tmp_path / "sharp.jpg", noise_image()))
    assert verdict.keep and verdict.reason == ""
    assert verdict.scores["sharpness"] > 500


def test_blurred_version_is_rejected(tmp_path: Path) -> None:
    blurred = cv2.GaussianBlur(noise_image(), (0, 0), 6)
    verdict = judge_file(save(tmp_path / "blur.jpg", blurred))
    assert not verdict.keep
    assert verdict.reason.startswith("blurry (sharpness ") and verdict.reason.endswith("< 50)")
    assert verdict.scores["sharpness"] < 50


def test_shallow_depth_of_field_is_kept(tmp_path: Path) -> None:
    frame = cv2.GaussianBlur(noise_image(), (0, 0), 6)
    patch = noise_image(400, 400, seed=3)
    frame[200:600, 300:700] = patch  # in focus: the subject; everything else is soft
    verdict = judge_file(save(tmp_path / "bokeh.jpg", frame))
    assert verdict.keep and verdict.scores["sharpness"] > 500


def test_flat_image_scores_zero_and_is_rejected(tmp_path: Path) -> None:
    flat = np.full((600, 800, 3), 128, dtype=np.uint8)
    verdict = judge_file(save(tmp_path / "flat.jpg", flat))
    assert verdict.scores["sharpness"] < 1 and not verdict.keep
    assert sharpness_score(flat) == 0.0


def test_a_photo_too_dark_to_measure_is_not_called_blurry(tmp_path: Path) -> None:
    """-5 EV: the noise is stronger than the detail; the reason is the darkness."""
    dark = (noise_image().astype(np.float32) / 32).astype(np.uint8)
    verdict = judge_file(save(tmp_path / "dark.jpg", dark))
    assert not verdict.keep
    assert verdict.reason.startswith("too dark to judge the sharpness (mean luma ")
    assert "blurry" not in verdict.reason
    assert verdict.scores["sharpness"] < 50


def test_a_photo_too_bright_to_measure_is_not_called_blurry(tmp_path: Path) -> None:
    bright = 255 - (noise_image().astype(np.float32) / 32).astype(np.uint8)
    verdict = judge_file(save(tmp_path / "bright.jpg", bright))
    assert not verdict.keep
    assert verdict.reason.startswith("too bright to judge the sharpness (mean luma ")


def test_a_sharp_dark_photo_is_still_kept(tmp_path: Path) -> None:
    """Stars on a black sky: darker than the limit, but sharp, so not rejected."""
    rng = np.random.default_rng(0)
    sky = np.full((800, 1000, 3), 3, dtype=np.uint8)
    sky[rng.integers(0, 800, 2000), rng.integers(0, 1000, 2000)] = 255
    assert sky.mean() < 8
    verdict = judge_file(save(tmp_path / "stars.jpg", sky))
    assert verdict.keep and verdict.scores["sharpness"] >= 50


def test_a_blurry_photo_of_normal_brightness_is_still_rejected(tmp_path: Path) -> None:
    dim = cv2.GaussianBlur(noise_image(), (0, 0), 6) // 2  # mean about 64: dim, not too dark
    verdict = judge_file(save(tmp_path / "dim.jpg", dim))
    assert not verdict.keep and verdict.reason.startswith("blurry")


def test_score_uses_the_90th_percentile_of_tiles() -> None:
    frame = np.full((800, 800, 3), 128, dtype=np.uint8)
    rng = np.random.default_rng(1)
    # 8 of 64 tiles (12.5 %) carry texture: the 90th percentile sees it
    frame[0:100, 0:800] = rng.integers(0, 256, (100, 800, 3), dtype=np.uint8)
    assert sharpness_score(frame) > 500
    # a single textured tile (1.6 %) is not enough
    frame = np.full((800, 800, 3), 128, dtype=np.uint8)
    frame[0:100, 0:100] = rng.integers(0, 256, (100, 100, 3), dtype=np.uint8)
    assert sharpness_score(frame) < 1


@pytest.mark.parametrize(
    ("strictness", "below", "at"),
    [("low", 49.9, 50.0), ("medium", 79.9, 80.0), ("high", 119.9, 120.0)],
)
def test_strictness_thresholds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, strictness: str, below: float, at: float
) -> None:
    path = save(tmp_path / "x.jpg", noise_image(80, 60))
    options = {"strictness": strictness}
    monkeypatch.setattr(judge_blur, "sharpness_score", lambda image: below)
    assert not judge_file(path, options).keep
    monkeypatch.setattr(judge_blur, "sharpness_score", lambda image: at)
    assert judge_file(path, options).keep


def test_default_strictness_is_low(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = save(tmp_path / "x.jpg", noise_image(80, 60))
    monkeypatch.setattr(judge_blur, "sharpness_score", lambda image: 60.0)
    assert judge_file(path).keep
    assert not judge_file(path, {"strictness": "medium"}).keep


def test_numeric_threshold_overrides_strictness(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = save(tmp_path / "x.jpg", noise_image(80, 60))
    monkeypatch.setattr(judge_blur, "sharpness_score", lambda image: 150.0)
    verdict = judge_file(path, {"strictness": "low", "threshold": 200.0})
    assert not verdict.keep and verdict.reason == "blurry (sharpness 150 < 200)"
    assert judge_file(path, {"strictness": "high", "threshold": 100}).keep


def test_reason_format(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = save(tmp_path / "x.jpg", noise_image(80, 60))
    monkeypatch.setattr(judge_blur, "sharpness_score", lambda image: 46.2)
    verdict = judge_file(path)
    assert verdict.reason == "blurry (sharpness 46 < 50)"
    assert verdict.scores == {"sharpness": 46.2}


@pytest.mark.parametrize(
    ("options", "fragment"),
    [
        ({"strictnes": "low"}, "unknown option"),
        ({"strictness": "extreme"}, "strictness"),
        ({"strictness": 3}, "strictness"),
        ({"threshold": "high"}, "threshold"),
        ({"threshold": True}, "threshold"),
        ({"threshold": 0}, "threshold"),
        ({"threshold": -5.0}, "threshold"),
    ],
)
def test_option_validation(options: dict[str, Any], fragment: str) -> None:
    problems = BlurJudge().validate_options(options)
    assert problems and any(fragment in p for p in problems)


def test_valid_options() -> None:
    judge = BlurJudge()
    assert judge.validate_options({}) == []
    assert judge.validate_options({"strictness": "high", "threshold": 75}) == []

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


def pattern_image(width: int = 1000, height: int = 800, seed: int = 0) -> Any:
    """A picture with structure: bands of different widths and brightness."""
    rng = np.random.default_rng(seed)
    image = np.full((height, width, 3), 128, dtype=np.uint8)
    x = 0
    while x < width:
        band = int(rng.integers(8, 40))
        image[:, x : x + band] = int(rng.integers(20, 236))
        x += band
    image[::7, :, :] = np.clip(image[::7, :, :].astype(int) // 2 + 40, 0, 255)
    return image


def foggy_image(width: int = 1000, height: int = 800) -> Any:
    """A picture with a low contrast: a soft horizon in the haze."""
    image = np.full((height, width, 3), 128, dtype=np.uint8)
    image[:, :, 0] = 140
    image[:, :, 2] = 120
    image[height // 2 + 50 :, :] -= 14
    rng = np.random.default_rng(2)
    return np.clip(image.astype(int) + rng.normal(0, 1.0, image.shape), 0, 255).astype(np.uint8)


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
    verdict = judge_file(save(tmp_path / "sharp.jpg", pattern_image()))
    assert verdict.keep and verdict.reason == ""
    assert verdict.scores["sharpness"] > 500


def test_blurred_version_is_rejected(tmp_path: Path) -> None:
    blurred = cv2.GaussianBlur(pattern_image(), (0, 0), 6)
    verdict = judge_file(save(tmp_path / "blur.jpg", blurred))
    assert not verdict.keep
    assert verdict.reason.startswith("blurry (sharpness ") and verdict.reason.endswith("< 50)")
    assert verdict.scores["sharpness"] < 50


def test_a_picture_with_little_contrast_is_not_blurry(tmp_path: Path) -> None:
    """A soft horizon in the haze has a low contrast, but its edge is sharp (#3)."""
    verdict = judge_file(save(tmp_path / "fog.jpg", foggy_image()))
    assert verdict.keep
    assert verdict.scores["sharpness"] > 50


def test_a_blurry_picture_with_a_lot_of_contrast_is_rejected(tmp_path: Path) -> None:
    """A lot of contrast is not sharpness: the edges are blurred (#3)."""
    frame = np.full((800, 1000, 3), 210, dtype=np.uint8)
    frame[420:, :] = 30
    cv2.circle(frame, (400, 300), 150, 40, -1)
    frame = cv2.GaussianBlur(frame, (0, 0), 8)
    verdict = judge_file(save(tmp_path / "blur.jpg", frame))
    assert not verdict.keep
    assert verdict.scores["sharpness"] < 50


def test_shallow_depth_of_field_is_kept(tmp_path: Path) -> None:
    frame = cv2.GaussianBlur(pattern_image(), (0, 0), 6)
    patch = pattern_image(400, 400, seed=3)
    frame[200:600, 300:700] = patch  # in focus: the subject; everything else is soft
    verdict = judge_file(save(tmp_path / "bokeh.jpg", frame))
    assert verdict.keep and verdict.scores["sharpness"] > 500


def test_flat_image_scores_zero_and_is_rejected(tmp_path: Path) -> None:
    flat = np.full((600, 800, 3), 128, dtype=np.uint8)
    verdict = judge_file(save(tmp_path / "flat.jpg", flat))
    assert verdict.scores["sharpness"] < 1 and not verdict.keep
    assert sharpness_score(flat) == 0.0


def test_a_photo_too_dark_to_judge_is_not_called_blurry(tmp_path: Path) -> None:
    """A dark photo is underexposed, not out of focus: the `exposure` judge says so (#4)."""
    frame = np.full((800, 1000, 3), 4, dtype=np.uint8)
    frame[::3, :, :] = 7
    verdict = judge_file(save(tmp_path / "dark.jpg", frame))
    assert verdict.keep
    assert verdict.scores["sharpness"] < 50
    assert any("too dark" in hint for hint in verdict.hints)


def test_the_darkness_limit_is_an_option(tmp_path: Path) -> None:
    frame = np.full((800, 1000, 3), 20, dtype=np.uint8)
    frame[::3, :, :] = 26
    path = save(tmp_path / "dark.jpg", frame)
    assert not judge_file(path).keep  # dark, but bright enough to judge
    verdict = judge_file(path, {"min_luma": 30})
    assert verdict.keep and any("too dark" in hint for hint in verdict.hints)


def test_score_looks_at_the_sharpest_tile() -> None:
    """The sharpest part of the picture decides, not the average of the tiles (#3)."""
    frame = np.full((800, 800, 3), 128, dtype=np.uint8)
    rng = np.random.default_rng(1)
    # a single sharp tile (1.6 % of the picture) is enough
    frame[0:100, 0:100] = rng.integers(0, 256, (100, 100, 3), dtype=np.uint8)
    assert sharpness_score(frame) > 50
    # a picture without any edge has nothing to say
    frame = np.full((800, 800, 3), 128, dtype=np.uint8)
    assert sharpness_score(frame) == 0.0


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
        ({"min_luma": -1}, "min_luma"),
        ({"min_luma": 300}, "min_luma"),
        ({"min_luma": True}, "min_luma"),
    ],
)
def test_option_validation(options: dict[str, Any], fragment: str) -> None:
    problems = BlurJudge().validate_options(options)
    assert problems and any(fragment in p for p in problems)


def test_valid_options() -> None:
    judge = BlurJudge()
    assert judge.validate_options({}) == []
    assert judge.validate_options({"strictness": "high", "threshold": 75}) == []
    assert judge.validate_options({"min_luma": 12}) == []

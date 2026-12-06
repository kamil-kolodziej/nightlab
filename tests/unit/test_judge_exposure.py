"""The `exposure` judge: clipping and brightness extremes."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from nightlab.plugin import JudgeInput, ToolContext
from nightlab.tools.judge_exposure import ExposureJudge


def save(path: Path, gray_value: int, patch: tuple[float, int] | None = None) -> Path:
    """A 400x300 frame of one grey level; `patch` = (fraction of the area, grey level)."""
    image = np.full((300, 400), gray_value, dtype=np.uint8)
    if patch:
        rows = round(300 * patch[0])
        image[:rows] = patch[1]
    Image.fromarray(image).convert("RGB").save(path, format="JPEG", quality=100, subsampling=0)
    return path


def judge(path: Path, **options: Any) -> Any:
    photo = JudgeInput(path.stem, path, "jpeg", [], {})
    return ExposureJudge().judge(photo, ToolContext(photo_id=path.stem, options=options))


def test_declaration() -> None:
    tool = ExposureJudge()
    assert tool.name == "exposure" and tool.steps == {"cull"} and tool.group is False
    assert tool.accepts == {"raw", "tiff", "jpeg"}
    assert not getattr(tool, "requires_models", ()) and not getattr(tool, "requires_packages", ())


def test_normal_frame_is_kept_with_scores(tmp_path: Path) -> None:
    verdict = judge(save(tmp_path / "ok.jpg", 120))
    assert verdict.keep and verdict.hints == ()
    assert verdict.scores["mean_luma"] == pytest.approx(120, abs=1)
    assert verdict.scores["clipped_highlights"] == 0 and verdict.scores["clipped_shadows"] == 0


def test_blown_out_frame_is_rejected(tmp_path: Path) -> None:
    verdict = judge(save(tmp_path / "white.jpg", 255))
    assert not verdict.keep and "highlights" in verdict.reason
    assert verdict.scores["clipped_highlights"] == pytest.approx(100, abs=0.1)


def test_black_frame_is_rejected(tmp_path: Path) -> None:
    verdict = judge(save(tmp_path / "black.jpg", 0))
    assert not verdict.keep and "dark" in verdict.reason
    assert verdict.scores["clipped_shadows"] == pytest.approx(100, abs=0.1)


def test_bright_but_not_extreme_is_kept_at_low(tmp_path: Path) -> None:
    verdict = judge(save(tmp_path / "bright.jpg", 100, patch=(0.3, 255)))
    assert verdict.keep  # 30 % blown highlights is below the 40 % limit
    assert verdict.scores["clipped_highlights"] == pytest.approx(30, abs=1)


def test_medium_strictness_rejects_what_low_keeps(tmp_path: Path) -> None:
    path = save(tmp_path / "bright.jpg", 100, patch=(0.3, 255))
    assert judge(path, strictness="low").keep
    assert not judge(path, strictness="high").keep


def test_hint_for_moderate_clipping(tmp_path: Path) -> None:
    verdict = judge(save(tmp_path / "hint.jpg", 100, patch=(0.08, 255)))
    assert verdict.keep and verdict.hints == ("8 % highlights clipped",)


def test_hint_for_clipped_shadows(tmp_path: Path) -> None:
    verdict = judge(save(tmp_path / "shadow.jpg", 100, patch=(0.2, 0)))
    assert verdict.keep and verdict.hints == ("20 % shadows clipped",)


def test_numeric_overrides(tmp_path: Path) -> None:
    path = save(tmp_path / "bright.jpg", 100, patch=(0.3, 255))
    assert not judge(path, max_highlights=20).keep
    assert judge(save(tmp_path / "dim.jpg", 20)).keep
    assert not judge(tmp_path / "dim.jpg", min_luma=30).keep


def test_option_validation() -> None:
    check = ExposureJudge().validate_options
    assert check({"strictness": "medium", "max_highlights": 30, "min_luma": 5}) == []
    assert check({"strictness": "extreme"}) and check({"max_highlights": 0})
    assert check({"max_highlights": 120}) and check({"bogus": 1}) and check({"min_luma": True})

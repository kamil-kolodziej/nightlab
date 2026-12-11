"""The `duplicates` judge: near-identical frames regardless of capture time."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from nightlab.plugin import JudgeInput, ToolContext
from nightlab.preview import load_preview
from nightlab.tools.judge_blur import sharpness_score
from nightlab.tools.judge_duplicates import DuplicatesJudge
from nightlab.tools.source_quality import SourceQuality, rank_key


def scene(seed: int) -> Any:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return cv2.resize(small, (800, 600), interpolation=cv2.INTER_CUBIC)


def save(path: Path, bgr: Any, quality: int = 95) -> Path:
    Image.fromarray(bgr[:, :, ::-1], "RGB").save(path, format="JPEG", quality=quality)
    return path


def sharpen_noise(bgr: Any, seed: int = 1) -> Any:
    rng = np.random.default_rng(seed)
    return np.clip(bgr.astype(int) + rng.integers(-40, 41, bgr.shape), 0, 255).astype(np.uint8)


def photos(
    paths: list[Path],
    scores: dict[str, dict[str, float]] | None = None,
) -> list[Any]:
    scores = scores or {}
    return [JudgeInput(p.stem, p, "jpeg", [], scores.get(p.stem, {})) for p in paths]


def run(inputs: list[Any], **options: Any) -> Any:
    return DuplicatesJudge().judge_group(inputs, ToolContext(photo_id="", options=options))


def test_declaration() -> None:
    tool = DuplicatesJudge()
    assert tool.name == "duplicates" and tool.group is True and tool.steps == {"cull"}


def test_best_of_near_identical_frames_is_kept(tmp_path: Path) -> None:
    base = scene(1)
    soft = cv2.GaussianBlur(base, (0, 0), 1.5)
    paths = [
        save(tmp_path / "A1.jpg", soft),
        save(tmp_path / "A2.jpg", sharpen_noise(base)),
        save(tmp_path / "A3.jpg", cv2.GaussianBlur(base, (0, 0), 3)),
    ]
    verdicts = run(photos(paths))
    assert verdicts["A2"].keep
    for stem in ("A1", "A3"):
        assert not verdicts[stem].keep and verdicts[stem].reason == "duplicate of A2"
    assert verdicts["A2"].scores["duplicate_size"] == 3


def test_different_scenes_are_not_duplicates(tmp_path: Path) -> None:
    paths = [save(tmp_path / f"S{i}.jpg", scene(i)) for i in (1, 2, 3)]
    assert all(v.keep for v in run(photos(paths)).values())


def test_rank_by_uses_scores_of_earlier_judges(tmp_path: Path) -> None:
    """The scores of the earlier judges decide between copies of the same quality."""
    base = scene(4)
    paths = [save(tmp_path / "B1.jpg", base), save(tmp_path / "B2.jpg", base)]
    scores = {
        "B1": {"eyes_open": 0.9, "sharpness": 10.0},
        "B2": {"eyes_open": 0.1, "sharpness": 99.0},
    }
    verdicts = run(photos(paths, scores))
    assert verdicts["B1"].keep and not verdicts["B2"].keep
    assert verdicts["B2"].reason == "duplicate of B1"


def test_rank_by_option(tmp_path: Path) -> None:
    base = scene(4)
    paths = [save(tmp_path / "C1.jpg", base), save(tmp_path / "C2.jpg", base)]
    scores = {
        "C1": {"eyes_open": 0.9, "sharpness": 10.0},
        "C2": {"eyes_open": 0.1, "sharpness": 99.0},
    }
    verdicts = run(photos(paths, scores), rank_by=["sharpness"])
    assert verdicts["C2"].keep and not verdicts["C1"].keep


def test_the_original_is_kept_and_not_the_smaller_copy(tmp_path: Path) -> None:
    """A smaller copy does not win because the artefacts of the JPEG make it look sharper (#5)."""
    base = scene(9)
    original = save(tmp_path / "D1.jpg", base)
    copy = save(tmp_path / "D2.jpg", cv2.resize(base, (600, 450), interpolation=cv2.INTER_AREA), 80)
    copy_is_sharper = sharpness_score(load_preview(JudgeInput("D2", copy, "jpeg", [], {})))
    original_is_sharper = sharpness_score(load_preview(JudgeInput("D1", original, "jpeg", [], {})))
    assert copy_is_sharper > original_is_sharper  # the artefacts of the JPEG
    verdicts = run(photos([original, copy]))
    assert verdicts["D1"].keep and not verdicts["D2"].keep
    assert verdicts["D2"].reason == "duplicate of D1"
    assert verdicts["D1"].scores["source_pixels"] == 800 * 600
    assert verdicts["D2"].scores["source_pixels"] == 600 * 450


def test_the_source_decides_before_the_scores(tmp_path: Path) -> None:
    """The better file wins even when the scores of the preview say the opposite (#5)."""
    base = scene(10)
    paths = [
        save(tmp_path / "G1.jpg", cv2.resize(base, (600, 450), interpolation=cv2.INTER_AREA), 80),
        save(tmp_path / "G2.jpg", base),
    ]
    scores = {"G1": {"eyes_open": 1.0, "sharpness": 500.0}, "G2": {"eyes_open": 0.0}}
    verdicts = run(photos(paths, scores))
    assert verdicts["G2"].keep and not verdicts["G1"].keep


def test_a_lossless_file_wins_before_a_jpeg(tmp_path: Path) -> None:
    """A TIFF keeps more of the picture than a JPEG of the same size (#5)."""
    base = scene(11)
    jpeg = save(tmp_path / "H1.jpg", base)
    tiff = tmp_path / "H2.tif"
    Image.fromarray(base[:, :, ::-1], "RGB").save(tiff)
    inputs = [
        JudgeInput("H1", jpeg, "jpeg", [], {}),
        JudgeInput("H2", tiff, "tiff", [], {}),
    ]
    verdicts = run(inputs)
    assert verdicts["H2"].keep and not verdicts["H1"].keep
    assert verdicts["H2"].scores["source_kind"] == 2 and verdicts["H1"].scores["source_kind"] == 1


def test_a_raw_wins_before_a_jpeg() -> None:
    """The kind of the file decides before the resolution (#5)."""
    raw = SourceQuality(kind=3, pixels=0, size=0)
    jpeg = SourceQuality(kind=1, pixels=800 * 600, size=1000)
    order = sorted([jpeg, raw], key=lambda quality: rank_key(quality, {}, []))
    assert order == [raw, jpeg]


def test_the_old_order_is_still_possible(tmp_path: Path) -> None:
    """`prefer_source = false` ranks the copies by the scores of the preview only (#5)."""
    base = scene(13)
    paths = [
        save(tmp_path / "J1.jpg", cv2.resize(base, (600, 450), interpolation=cv2.INTER_AREA), 80),
        save(tmp_path / "J2.jpg", base),
    ]
    scores = {"J1": {"eyes_open": 1.0, "sharpness": 500.0}, "J2": {"eyes_open": 0.0}}
    verdicts = run(photos(paths, scores), prefer_source=False)
    assert verdicts["J1"].keep and not verdicts["J2"].keep


def test_hash_distance_zero_keeps_slightly_different_frames(tmp_path: Path) -> None:
    base = scene(7)
    other = base.copy()
    other[:300, :400] = 255 - other[:300, :400]
    paths = [save(tmp_path / "D1.jpg", base), save(tmp_path / "D2.jpg", other)]
    assert all(v.keep for v in run(photos(paths), hash_distance=0).values())


def test_unreadable_photo_is_kept_with_a_hint(tmp_path: Path) -> None:
    good = save(tmp_path / "E1.jpg", scene(1))
    bad = tmp_path / "E2.jpg"
    bad.write_bytes(b"not an image")
    verdicts = run(photos([good, bad]))
    assert verdicts["E2"].keep and verdicts["E2"].hints
    assert verdicts["E1"].keep


def test_every_photo_gets_a_verdict(tmp_path: Path) -> None:
    paths = [save(tmp_path / f"F{i}.jpg", scene(i)) for i in range(4)]
    assert set(run(photos(paths))) == {"F0", "F1", "F2", "F3"}


def test_option_validation() -> None:
    check = DuplicatesJudge().validate_options
    assert check({"hash_distance": 4, "rank_by": ["eyes_open"]}) == []
    assert check({"hash_distance": -1}) and check({"hash_distance": 65})
    assert check({"rank_by": []}) and check({"rank_by": [3]}) and check({"x": 1})
    assert check({"prefer_source": "yes"}) and check({"prefer_source": 1})
    assert check({"prefer_source": False}) == []

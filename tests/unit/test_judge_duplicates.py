"""The `duplicates` judge: near-identical frames regardless of capture time."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

from nightlab.plugin import JudgeInput, PhotoError, ToolContext
from nightlab.tools.judge_duplicates import DuplicatesJudge


def scene(seed: int) -> Any:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return cv2.resize(small, (800, 600), interpolation=cv2.INTER_CUBIC)


def save(path: Path, bgr: Any) -> Path:
    Image.fromarray(bgr[:, :, ::-1], "RGB").save(path, format="JPEG", quality=95)
    return path


def sharpen_noise(bgr: Any, seed: int = 1) -> Any:
    rng = np.random.default_rng(seed)
    return np.clip(bgr.astype(int) + rng.integers(-40, 41, bgr.shape), 0, 255).astype(np.uint8)


def photos(paths: list[Path], scores: dict[str, dict[str, float]] | None = None) -> list[Any]:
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


def test_duplicates_report_a_group_key_and_the_group(tmp_path: Path) -> None:
    base = scene(1)
    paths = [
        save(tmp_path / "A1.jpg", cv2.GaussianBlur(base, (0, 0), 1.5)),
        save(tmp_path / "A2.jpg", sharpen_noise(base)),
        save(tmp_path / "A3.jpg", cv2.GaussianBlur(base, (0, 0), 3)),
        save(tmp_path / "B1.jpg", scene(2)),
    ]
    verdicts = run(photos(paths))
    for stem in ("A1", "A2", "A3"):
        assert dict(verdicts[stem].details) == {
            "group_key": "A1",
            "group_kind": "duplicates",
            "members": ["A1", "A2", "A3"],
            "kept": ["A2"],
            "best": "A2",
        }
    assert verdicts["A2"].scores["duplicate_group"] == 1  # the numeric ids stay
    assert dict(verdicts["B1"].details) == {}


def test_different_scenes_are_not_duplicates(tmp_path: Path) -> None:
    paths = [save(tmp_path / f"S{i}.jpg", scene(i)) for i in (1, 2, 3)]
    assert all(v.keep for v in run(photos(paths)).values())


def test_rank_by_uses_scores_of_earlier_judges(tmp_path: Path) -> None:
    base = scene(4)
    paths = [save(tmp_path / "B1.jpg", base), save(tmp_path / "B2.jpg", sharpen_noise(base))]
    scores = {
        "B1": {"eyes_open": 0.9, "sharpness": 10.0},
        "B2": {"eyes_open": 0.1, "sharpness": 99.0},
    }
    verdicts = run(photos(paths, scores))
    assert verdicts["B1"].keep and not verdicts["B2"].keep
    assert verdicts["B2"].reason == "duplicate of B1"


def test_rank_by_option(tmp_path: Path) -> None:
    base = scene(4)
    paths = [save(tmp_path / "C1.jpg", base), save(tmp_path / "C2.jpg", sharpen_noise(base))]
    scores = {
        "C1": {"eyes_open": 0.9, "sharpness": 10.0},
        "C2": {"eyes_open": 0.1, "sharpness": 99.0},
    }
    verdicts = run(photos(paths, scores), rank_by=["sharpness"])
    assert verdicts["C2"].keep and not verdicts["C1"].keep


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


def test_a_partly_missing_rank_key_is_reported(tmp_path: Path) -> None:
    base = scene(4)
    paths = [
        save(tmp_path / "D1.jpg", base),
        save(tmp_path / "D2.jpg", sharpen_noise(base)),
        save(tmp_path / "D3.jpg", cv2.GaussianBlur(base, (0, 0), 2)),
    ]
    scores = {
        "D1": {"eyes_open": 0.9, "sharpness": 10.0},
        "D2": {"sharpness": 99.0},
        "D3": {"sharpness": 20.0},
    }
    verdicts = run(photos(paths, scores))
    assert verdicts["D1"].keep  # D2 and D3 have no eyes_open: they rank below D1 on it
    hints = [hint for verdict in verdicts.values() for hint in verdict.hints]
    assert hints == ["duplicates: eyes_open missing for D2, D3, ranked last on it"]
    assert verdicts["D1"].hints == tuple(hints)  # the hint sits on the best (kept) photo


def test_the_hint_lists_three_names_and_counts_the_rest(tmp_path: Path) -> None:
    base = scene(4)
    paths = [
        save(tmp_path / f"G{i}.jpg", sharpen_noise(base, seed=i) if i else base) for i in range(5)
    ]
    scores = {"G0": {"eyes_open": 0.9, "sharpness": 1.0}} | {
        f"G{i}": {"sharpness": float(i)} for i in range(1, 5)
    }
    verdicts = run(photos(paths, scores))
    hints = [hint for verdict in verdicts.values() for hint in verdict.hints]
    assert hints == ["duplicates: eyes_open missing for G1, G2, G3 and 1 more, ranked last on it"]


def test_no_hint_when_every_rank_key_is_available(tmp_path: Path) -> None:
    base = scene(4)
    paths = [save(tmp_path / "E1.jpg", base), save(tmp_path / "E2.jpg", sharpen_noise(base))]
    scores = {"E1": {"eyes_open": 0.9, "sharpness": 10.0}, "E2": {"eyes_open": 1, "sharpness": 9}}
    assert not any(v.hints for v in run(photos(paths, scores)).values())


def test_a_rank_key_nobody_has_gives_no_hint(tmp_path: Path) -> None:
    base = scene(4)
    paths = [save(tmp_path / "F1.jpg", base), save(tmp_path / "F2.jpg", sharpen_noise(base))]
    assert not any(v.hints for v in run(photos(paths)).values())


def test_members_farther_apart_than_hash_distance_are_not_rejected_against_each_other(
    tmp_path: Path,
) -> None:
    # Star layout: the first frame A is within 6 of both others, but B and C differ by 10.
    base = scene(7)
    near_b, near_c = base.copy(), base.copy()
    near_b[:150, :200] = 255 - near_b[:150, :200]
    near_c[:150, 600:] = 255 - near_c[:150, 600:]
    paths = [
        save(tmp_path / "A1.jpg", base),
        save(tmp_path / "B1.jpg", near_b),
        save(tmp_path / "C1.jpg", near_c),
    ]
    scores = {"A1": {"sharpness": 1.0}, "B1": {"sharpness": 9.0}, "C1": {"sharpness": 5.0}}
    verdicts = run(photos(paths, scores), hash_distance=6)
    assert verdicts["B1"].keep  # the best frame
    assert not verdicts["A1"].keep and verdicts["A1"].reason == "duplicate of B1"
    assert verdicts["C1"].keep  # a twin of A1, but not of B1, the frame it would be rejected for
    assert verdicts["B1"].scores["duplicate_size"] == 2  # B1 and A1 only


def test_frames_left_over_from_a_group_are_grouped_among_themselves(tmp_path: Path) -> None:
    # Like the star layout, but C1 and D1 are identical: far from the best frame B1, they are
    # twins of each other, so one of them is rejected.
    base = scene(7)
    near_b, near_c = base.copy(), base.copy()
    near_b[:150, :200] = 255 - near_b[:150, :200]
    near_c[:150, 600:] = 255 - near_c[:150, 600:]
    paths = [
        save(tmp_path / "A1.jpg", base),
        save(tmp_path / "B1.jpg", near_b),
        save(tmp_path / "C1.jpg", near_c),
        save(tmp_path / "D1.jpg", near_c),
    ]
    scores = {
        "A1": {"sharpness": 1.0},
        "B1": {"sharpness": 9.0},
        "C1": {"sharpness": 5.0},
        "D1": {"sharpness": 4.0},
    }
    verdicts = run(photos(paths, scores), hash_distance=6)
    assert verdicts["A1"].reason == "duplicate of B1" and verdicts["B1"].keep
    assert verdicts["C1"].keep
    assert verdicts["D1"].reason == "duplicate of C1"
    assert verdicts["B1"].scores["duplicate_group"] != verdicts["C1"].scores["duplicate_group"]
    assert verdicts["C1"].scores["duplicate_size"] == 2


def save_quality(path: Path, bgr: Any, quality: int) -> Path:
    Image.fromarray(bgr[:, :, ::-1], "RGB").save(path, format="JPEG", quality=quality)
    return path


def test_the_original_beats_a_smaller_lower_quality_copy_that_scores_sharper(
    tmp_path: Path,
) -> None:
    # Issue #5: a 75 % copy saved at q80 is "sharper" on the preview (artefacts).
    base = scene(8)
    copy = cv2.resize(base, (600, 450), interpolation=cv2.INTER_AREA)
    paths = [
        save_quality(tmp_path / "A1_copy.jpg", copy, 80),
        save_quality(tmp_path / "B1_original.jpg", base, 95),
    ]
    scores = {
        "A1_copy": {"eyes_open": 0.9, "sharpness": 150.0},
        "B1_original": {"eyes_open": 0.9, "sharpness": 100.0},
    }
    verdicts = run(photos(paths, scores))
    assert verdicts["B1_original"].keep
    assert verdicts["A1_copy"].reason == "duplicate of B1_original"


def test_a_raw_beats_its_jpeg_twin_even_when_the_jpeg_scores_better(tmp_path: Path) -> None:
    base = scene(9)
    jpeg = save(tmp_path / "A1.jpg", base)
    raw = tmp_path / "B1.dng"
    raw.write_bytes(b"raw")  # not decoded: the preview comes from the camera JPEG
    inputs = [
        JudgeInput("A1", jpeg, "jpeg", [], {"sharpness": 90.0}),
        JudgeInput("B1", raw, "raw", [jpeg], {"sharpness": 10.0}),
    ]
    verdicts = run(inputs)
    assert verdicts["B1"].keep and verdicts["A1"].reason == "duplicate of B1"


def pad_to(path: Path, size: int) -> Path:
    """Append trailing bytes (ignored by JPEG readers) so the file has exactly `size` bytes."""
    with path.open("ab") as fh:
        fh.write(b"\0" * (size - path.stat().st_size))
    return path


def test_closed_eyes_in_a_slightly_larger_file_do_not_win(tmp_path: Path) -> None:
    # Issue #21: the file size must not be ranked before the scores.
    base = scene(10)
    paths = [
        pad_to(save(tmp_path / "A1.jpg", base), 2_400_000),
        pad_to(save(tmp_path / "B1.jpg", base), 2_400_100),
    ]
    scores = {"A1": {"eyes_open": 0.95}, "B1": {"eyes_open": 0.10}}
    verdicts = run(photos(paths, scores))
    assert verdicts["A1"].keep and verdicts["B1"].reason == "duplicate of A1"


def test_scores_within_the_margin_leave_the_choice_to_the_larger_file(tmp_path: Path) -> None:
    # A lower quality re-encode of the same size picture can look a little sharper.
    base = scene(11)
    paths = [
        save_quality(tmp_path / "A1_reencoded.jpg", base, 60),
        save_quality(tmp_path / "B1_original.jpg", base, 95),
    ]
    scores = {"A1_reencoded": {"sharpness": 103.0}, "B1_original": {"sharpness": 100.0}}
    verdicts = run(photos(paths, scores), rank_by=["sharpness"])
    assert verdicts["B1_original"].keep
    assert verdicts["A1_reencoded"].reason == "duplicate of B1_original"


def test_a_clearly_sharper_copy_still_wins_over_a_larger_file(tmp_path: Path) -> None:
    base = scene(12)
    paths = [
        save_quality(tmp_path / "A1.jpg", base, 95),
        save_quality(tmp_path / "B1.jpg", base, 60),
    ]
    scores = {"A1": {"sharpness": 100.0}, "B1": {"sharpness": 130.0}}
    verdicts = run(photos(paths, scores), rank_by=["sharpness"])
    assert verdicts["B1"].keep and verdicts["A1"].reason == "duplicate of B1"


def test_no_missing_score_hint_when_the_source_decides(tmp_path: Path) -> None:
    # The RAW wins on its kind, before any score: the JPEG's eyes_open is not a reason to
    # say that the RAW lacks it.
    base = scene(13)
    jpeg = save(tmp_path / "A1.jpg", base)
    camera = save(tmp_path / "Bcam.jpg", base)
    raw = tmp_path / "B1.dng"
    raw.write_bytes(b"raw")
    inputs = [
        JudgeInput("A1", jpeg, "jpeg", [], {"eyes_open": 0.95}),
        JudgeInput("B1", raw, "raw", [camera], {}),
    ]
    verdicts = run(inputs)
    assert verdicts["B1"].keep and not verdicts["A1"].keep
    assert not verdicts["B1"].hints


def test_a_file_whose_size_cannot_be_read_is_not_dropped_by_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nightlab.tools import judge_duplicates

    base = scene(14)
    smaller = cv2.resize(base, (600, 450), interpolation=cv2.INTER_AREA)
    paths = [save(tmp_path / "A1.jpg", base), save(tmp_path / "B1.jpg", smaller)]
    real = judge_duplicates.open_checked

    def failing(source: Any, what: str = "image") -> Any:
        if Path(source).name == "B1.jpg":
            raise PhotoError("unreadable header")
        return real(source, what)

    monkeypatch.setattr(judge_duplicates, "open_checked", failing)
    scores = {"A1": {"sharpness": 100.0}, "B1": {"sharpness": 150.0}}
    verdicts = run(photos(paths, scores), rank_by=["sharpness"])
    assert verdicts["B1"].keep and verdicts["A1"].reason == "duplicate of B1"


def test_leftover_frames_form_their_own_group_with_their_own_key(tmp_path: Path) -> None:
    base = scene(7)
    near_b, near_c = base.copy(), base.copy()
    near_b[:150, :200] = 255 - near_b[:150, :200]
    near_c[:150, 600:] = 255 - near_c[:150, 600:]
    paths = [
        save(tmp_path / "A1.jpg", base),
        save(tmp_path / "B1.jpg", near_b),
        save(tmp_path / "C1.jpg", near_c),
        save(tmp_path / "D1.jpg", near_c),
    ]
    scores = {
        "A1": {"sharpness": 1.0},
        "B1": {"sharpness": 9.0},
        "C1": {"sharpness": 5.0},
        "D1": {"sharpness": 4.0},
    }
    verdicts = run(photos(paths, scores), hash_distance=6)
    assert dict(verdicts["B1"].details) == dict(verdicts["A1"].details)
    assert verdicts["A1"].details["members"] == ["A1", "B1"]
    assert verdicts["A1"].details["group_key"] == "A1" and verdicts["A1"].details["best"] == "B1"
    assert dict(verdicts["C1"].details) == dict(verdicts["D1"].details)
    assert verdicts["C1"].details["members"] == ["C1", "D1"]
    assert verdicts["C1"].details["group_key"] == "C1" and verdicts["C1"].details["kept"] == ["C1"]

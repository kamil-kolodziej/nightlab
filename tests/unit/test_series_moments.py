"""Series are built from moments: frames close in time, or one camera burst, belong together;
the look of a frame only splits a moment when the scene is clearly a different one."""

import logging
from pathlib import Path
from typing import Any

import pytest

from nightlab.plugin import JudgeInput, ToolContext
from nightlab.tools.judge_series import SeriesJudge
from tests.fake_programs import EXIFTOOL_JSON, install_program
from tests.unit.test_judge_series import (
    install_fake_hashes,
    kept,
    scene,
    shot,
    write,
)


def frames(tmp_path: Path, seconds: list[float]) -> list[JudgeInput]:
    """Shots taken at the given seconds (after 03:04:00); sharpness grows with the number."""
    photos = []
    for number, second in enumerate(seconds):
        whole = int(second)
        sub = f"{round((second - whole) * 100):02d}"
        path = write(
            tmp_path / f"S{number:02d}.jpg",
            scene("A"),
            taken=f"2026:01:02 03:04:{whole:02d}",
            sub=sub,
        )
        photos.append(shot(path, {"sharpness": float(number)}))
    return photos


def run(photos: list[JudgeInput], **options: Any) -> dict[str, Any]:
    ctx = ToolContext(photo_id="", options=options, logger=logging.getLogger("t"))
    return dict(SeriesJudge().judge_group(photos, ctx))


def hashes(monkeypatch: pytest.MonkeyPatch, values: list[int]) -> None:
    install_fake_hashes(monkeypatch, {f"S{i:02d}": v for i, v in enumerate(values)})


def test_defaults_are_three_seconds_twenty_eight_and_ten_seconds() -> None:
    from nightlab.tools import judge_series

    assert judge_series.DEFAULT_MOMENT_SECONDS == 3.0
    assert judge_series.DEFAULT_SPLIT_HASH_DISTANCE == 28
    assert judge_series.DEFAULT_MAX_SPAN_SECONDS == 10.0


def test_a_moving_subject_is_one_moment_although_the_frames_look_different(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sledding: every frame is a bit further down the slope. Compared with the first frame
    the last ones are far away (distance 25 and more), compared with their neighbour not."""
    hashes(monkeypatch, [0, 9, 18, 27, 36, 45])
    photos = frames(tmp_path, [0.0, 0.8, 1.6, 2.4, 3.2, 4.0])
    verdicts = run(photos)
    assert kept(verdicts) == ["S05"]
    assert all(v.scores["series_size"] == 6.0 for v in verdicts.values())


def test_an_extreme_change_between_neighbours_splits_the_moment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hashes(monkeypatch, [0, 5, 40, 44])  # 5 -> 40 is a different scene
    photos = frames(tmp_path, [0.0, 0.5, 1.0, 1.5])
    assert kept(run(photos)) == ["S01", "S03"]
    assert kept(run(photos, split_hash_distance=64)) == ["S03"]


def test_the_split_distance_is_exclusive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hashes(monkeypatch, [0, 28])
    photos = frames(tmp_path, [0.0, 1.0])
    assert kept(run(photos)) == ["S01"]  # 28 of 64 is still the same scene
    assert kept(run(photos, split_hash_distance=27)) == ["S00", "S01"]


def test_a_frame_without_a_hash_still_joins_its_moment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hash only splits: where it is missing nothing splits, so time decides."""
    from nightlab.tools import judge_series

    hashes(monkeypatch, [0, 0, 0, 0])
    photos = frames(tmp_path, [0.0, 1.0, 2.0, 3.0])
    real = judge_series.imagehash.phash
    calls = []

    def flaky(image: Any) -> Any:
        calls.append(1)
        if len(calls) == 2:  # the hash of S01
            raise RuntimeError("no hash")
        return real(image)

    monkeypatch.setattr(judge_series.imagehash, "phash", flaky)
    verdicts = run(photos)
    assert kept(verdicts) == ["S03"]
    assert any("could not compare" in hint for hint in verdicts["S01"].hints)


def test_a_frame_without_a_hash_still_joins_a_camera_burst(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exiftool: Path
) -> None:
    from nightlab.tools import judge_series

    hashes(monkeypatch, [0, 0, 0])
    photos = frames(tmp_path, [0.0, 20.0, 40.0])  # far apart: only the burst joins them
    tell(exiftool, photos, ["U"] * 3)

    def no_hash(image: Any) -> Any:
        raise RuntimeError("no hash")

    monkeypatch.setattr(judge_series.imagehash, "phash", no_hash)
    assert kept(run(photos)) == ["S02"]


def test_the_time_gap_to_the_previous_frame_decides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hashes(monkeypatch, [0, 0, 0, 0])
    photos = frames(tmp_path, [0.0, 3.0, 6.0, 9.5])  # 3 s steps, then 3.5 s
    assert kept(run(photos)) == ["S02", "S03"]  # three frames, then a new moment
    assert kept(run(photos, moment_seconds=4)) == ["S03"]


def test_a_moment_is_capped_by_the_span_unless_it_is_one_camera_burst(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hashes(monkeypatch, [0] * 14)
    photos = frames(tmp_path, [float(i) for i in range(14)])
    verdicts = run(photos)
    # one frame a second: the frames up to 10 s after the first form a moment, then a new one
    assert kept(verdicts) == ["S10", "S13"]
    assert kept(run(photos, max_span_seconds=100)) == ["S13"]


# -------------------------------------------------------------------- camera bursts
@pytest.fixture
def exiftool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import json

    answers = tmp_path / "exiftool.json"
    monkeypatch.setenv("FAKE_ARGS", str(tmp_path / "exiftool-args.txt"))
    monkeypatch.setenv("FAKE_JSON", str(answers))
    monkeypatch.setenv("FAKE_MODE", "ok")
    install_program(tmp_path, monkeypatch, "exiftool", EXIFTOOL_JSON)
    answers.write_text(json.dumps([]))
    return answers


def tell(exiftool: Path, photos: list[JudgeInput], uuids: list[str | None]) -> None:
    import json

    exiftool.write_text(
        json.dumps(
            [
                {"SourceFile": str(p.source_files[0]), **({"BurstUUID": u} if u else {})}
                for p, u in zip(photos, uuids, strict=True)
            ]
        )
    )


def test_a_camera_burst_is_one_moment_whatever_the_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exiftool: Path
) -> None:
    hashes(monkeypatch, [0] * 4)
    photos = frames(tmp_path, [0.0, 8.0, 16.0, 24.0])  # far beyond the moment and the span
    tell(exiftool, photos, ["U"] * 4)
    assert kept(run(photos)) == ["S03"]


def test_the_span_cap_applies_once_a_moment_is_not_only_a_burst(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exiftool: Path
) -> None:
    hashes(monkeypatch, [0] * 6)
    # S00-S02 follow each other by time (no burst), then S03 and S04 are burst-linked to the
    # previous frame but 12 s and more after the first one
    photos = frames(tmp_path, [0.0, 1.0, 2.0, 12.0, 13.0, 30.0])
    tell(exiftool, photos, [None, None, None, "U", "U", None])
    kept_stems = kept(run(photos))
    assert "S02" in kept_stems  # S00-S02 are a moment of their own
    assert "S00" not in kept_stems and "S01" not in kept_stems


def test_a_clearly_different_scene_splits_even_a_burst(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exiftool: Path
) -> None:
    hashes(monkeypatch, [0, 60])
    photos = frames(tmp_path, [0.0, 1.0])
    tell(exiftool, photos, ["U", "U"])
    assert kept(run(photos)) == ["S00", "S01"]


def test_the_light_series_ranks_the_whole_moment_and_keeps_keep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hashes(monkeypatch, [0, 5, 10, 15, 20])
    photos = frames(tmp_path, [0.0, 0.7, 1.4, 2.1, 2.8])
    verdicts = run(photos, keep=2)
    assert kept(verdicts) == ["S03", "S04"]
    assert verdicts["S00"].reason == "series: alternative to S04"


def test_the_shot_type_is_public() -> None:
    from nightlab.tools import judge_series, vlm_series

    assert judge_series.SeriesShot.__name__ == "SeriesShot"
    assert vlm_series.SeriesShot is judge_series.SeriesShot
    assert not hasattr(judge_series, "_" + "Shot")

"""The `series` judge: grouping burst shots and keeping the best of each series."""

import logging
from pathlib import Path
from typing import Any

import cv2
import imagehash
import numpy as np
import pytest
from PIL import ExifTags, Image

from nightlab.plugin import JudgeInput, ToolContext
from nightlab.tools.judge_series import SeriesJudge
from tests.fake_programs import EXIFTOOL_JSON, install_program


def scene(kind: str, textured: bool = True) -> Any:
    """A large-scale layout (what the perceptual hash sees) plus optional fine texture."""
    image = np.full((600, 800, 3), 90, dtype=np.uint8)
    if kind == "A":
        image[:, :400] = 230
        cv2.circle(image, (600, 300), 120, (20, 20, 20), -1)
    elif kind == "B":
        image[:300, :] = 220
        image[300:, 400:] = 30
        cv2.rectangle(image, (100, 350), (300, 550), (255, 255, 255), -1)
    elif kind == "C":
        for x in range(0, 800, 100):
            image[:, x : x + 50] = 240 if (x // 100) % 2 == 0 else 20
    if textured:
        rng = np.random.default_rng(5)
        noise = rng.integers(-60, 60, image.shape, dtype=np.int16)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return image


def write(
    path: Path,
    image: Any,
    taken: str | None = "2026:01:02 03:04:05",
    sub: str | None = None,
    offset: str | None = None,
) -> Path:
    exif = Image.Exif()
    if taken is not None:
        sub_ifd = exif.get_ifd(ExifTags.IFD.Exif)
        sub_ifd[ExifTags.Base.DateTimeOriginal] = taken
        if sub is not None:
            sub_ifd[ExifTags.Base.SubsecTimeOriginal] = sub
        if offset is not None:
            sub_ifd[ExifTags.Base.OffsetTimeOriginal] = offset
    Image.fromarray(image[:, :, ::-1], "RGB").save(path, format="JPEG", quality=95, exif=exif)
    return path


def shot(path: Path, scores: dict[str, float] | None = None) -> JudgeInput:
    return JudgeInput(path.stem, path, "jpeg", [path], scores or {})


def run(photos: list[JudgeInput], options: dict[str, Any] | None = None) -> dict[str, Any]:
    ctx = ToolContext(photo_id="", options=dict(options or {}), logger=logging.getLogger("t"))
    return dict(SeriesJudge().judge_group(photos, ctx))


def kept(verdicts: dict[str, Any]) -> list[str]:
    return sorted(stem for stem, v in verdicts.items() if v.keep)


def test_scene_helper_produces_distinct_hashes() -> None:
    def phash(kind: str) -> Any:
        return imagehash.phash(Image.fromarray(scene(kind)[:, :, ::-1]))

    assert phash("A") - phash("B") > 12 and phash("A") - phash("C") > 12
    blurred = cv2.GaussianBlur(scene("A"), (0, 0), 4)
    assert phash("A") - imagehash.phash(Image.fromarray(blurred[:, :, ::-1])) <= 12


def test_declaration() -> None:
    judge = SeriesJudge()
    assert judge.name == "series" and judge.steps == {"cull"} and judge.group is True
    assert judge.accepts == {"raw", "tiff", "jpeg"}


def test_three_shots_within_a_second_keep_the_sharpest(tmp_path: Path) -> None:
    photos = [
        shot(write(tmp_path / "S1.jpg", scene("A"), sub="00"), {"sharpness": 100.0}),
        shot(write(tmp_path / "S2.jpg", scene("A"), sub="30"), {"sharpness": 900.0}),
        shot(write(tmp_path / "S3.jpg", scene("A"), sub="60"), {"sharpness": 400.0}),
    ]
    verdicts = run(photos)
    assert kept(verdicts) == ["S2"]
    for stem in ("S1", "S3"):
        assert not verdicts[stem].keep
        assert verdicts[stem].reason == "series: alternative to S2"


def test_series_members_report_a_stable_group_key_and_the_group(tmp_path: Path) -> None:
    photos = [
        shot(write(tmp_path / "S1.jpg", scene("A"), sub="00"), {"sharpness": 100.0}),
        shot(write(tmp_path / "S2.jpg", scene("A"), sub="30"), {"sharpness": 900.0}),
        shot(write(tmp_path / "S3.jpg", scene("A"), sub="60"), {"sharpness": 400.0}),
        shot(write(tmp_path / "S4.jpg", scene("B"), taken="2026:01:02 03:10:00")),
    ]
    verdicts = run(photos)
    for stem in ("S1", "S2", "S3"):
        assert dict(verdicts[stem].details) == {
            "group_key": "S1",
            "group_kind": "series",
            "members": ["S1", "S2", "S3"],
            "kept": ["S2"],
            "best": "S2",
        }
    assert verdicts["S2"].scores["series_id"] == 1.0  # the numeric ids stay
    assert dict(verdicts["S4"].details) == {}  # a lone shot is no group


def test_the_group_key_survives_a_later_run_that_adds_photos(tmp_path: Path) -> None:
    first = [
        shot(write(tmp_path / "S2.jpg", scene("A"), sub="30"), {"sharpness": 900.0}),
        shot(write(tmp_path / "S3.jpg", scene("A"), sub="60"), {"sharpness": 400.0}),
    ]
    early = shot(write(tmp_path / "S1.jpg", scene("A"), sub="00"), {"sharpness": 100.0})
    other = shot(write(tmp_path / "T1.jpg", scene("B"), taken="2026:01:02 03:10:00"), {})
    other2 = shot(write(tmp_path / "T2.jpg", scene("B"), taken="2026:01:02 03:10:00", sub="30"), {})
    again = run(first)
    assert {v.details["group_key"] for v in again.values()} == {"S2"}
    # a new series that starts with another name gets its own key, an old one keeps its key
    later = run([*first, other, other2])
    assert {later[s].details["group_key"] for s in ("S2", "S3")} == {"S2"}
    assert {later[s].details["group_key"] for s in ("T1", "T2")} == {"T1"}
    assert run([*first, early])["S3"].details["group_key"] == "S1"  # new first member: new key


def test_same_time_but_different_scenes_stay_separate(tmp_path: Path) -> None:
    photos = [
        shot(write(tmp_path / "S1.jpg", scene("A")), {"sharpness": 100.0}),
        shot(write(tmp_path / "S2.jpg", scene("B")), {"sharpness": 200.0}),
        shot(write(tmp_path / "S3.jpg", scene("C")), {"sharpness": 300.0}),
    ]
    assert kept(run(photos)) == ["S1", "S2", "S3"]


def test_gap_larger_than_moment_seconds_separates(tmp_path: Path) -> None:
    photos = [
        shot(write(tmp_path / "S1.jpg", scene("A"), taken="2026:01:02 03:04:05"), {"sharpness": 1}),
        shot(write(tmp_path / "S2.jpg", scene("A"), taken="2026:01:02 03:04:09"), {"sharpness": 2}),
    ]
    assert kept(run(photos)) == ["S1", "S2"]  # 4 s apart, the default is 3 s
    assert kept(run(photos, {"moment_seconds": 5})) == ["S2"]


def test_subsecond_precision_is_used(tmp_path: Path) -> None:
    photos = [
        shot(
            write(tmp_path / "S1.jpg", scene("A"), taken="2026:01:02 03:04:05", sub="90"),
            {"sharpness": 1},
        ),
        shot(
            write(tmp_path / "S2.jpg", scene("A"), taken="2026:01:02 03:04:06", sub="10"),
            {"sharpness": 2},
        ),
    ]
    assert kept(run(photos, {"moment_seconds": 0.5})) == ["S2"]
    assert kept(run(photos, {"moment_seconds": 0.1})) == ["S1", "S2"]


def test_offset_is_taken_into_account(tmp_path: Path) -> None:
    photos = [
        shot(
            write(tmp_path / "S1.jpg", scene("A"), taken="2026:01:02 03:04:05", offset="+01:00"),
            {"sharpness": 1},
        ),
        shot(
            write(tmp_path / "S2.jpg", scene("A"), taken="2026:01:02 03:04:06", offset="+01:00"),
            {"sharpness": 2},
        ),
        shot(
            write(tmp_path / "S3.jpg", scene("A"), taken="2026:01:02 03:04:07", offset="+02:00"),
            {"sharpness": 3},
        ),
    ]
    # S3 was taken an hour earlier in UTC terms: not part of the series of S1 and S2
    assert kept(run(photos)) == ["S2", "S3"]


def test_photos_without_timestamp_are_never_grouped(tmp_path: Path) -> None:
    photos = [
        shot(write(tmp_path / "S1.jpg", scene("A"), taken=None), {"sharpness": 1}),
        shot(write(tmp_path / "S2.jpg", scene("A"), taken=None), {"sharpness": 2}),
        shot(write(tmp_path / "S3.jpg", scene("A")), {"sharpness": 3}),
    ]
    assert kept(run(photos)) == ["S1", "S2", "S3"]


def test_chain_of_close_shots_forms_one_series(tmp_path: Path) -> None:
    photos = [
        shot(
            write(tmp_path / f"S{i}.jpg", scene("A"), taken=f"2026:01:02 03:04:{5 + i * 1:02d}"),
            {"sharpness": float(i)},
        )
        for i in range(4)
    ]
    assert kept(run(photos, {"moment_seconds": 1.5})) == ["S3"]


def test_scene_change_splits_a_burst(tmp_path: Path) -> None:
    photos = [
        shot(write(tmp_path / "S1.jpg", scene("A"), sub="00"), {"sharpness": 1}),
        shot(write(tmp_path / "S2.jpg", scene("A"), sub="20"), {"sharpness": 2}),
        shot(write(tmp_path / "S3.jpg", scene("B"), sub="40"), {"sharpness": 3}),
        shot(write(tmp_path / "S4.jpg", scene("B"), sub="60"), {"sharpness": 4}),
    ]
    assert kept(run(photos, {"split_hash_distance": 12})) == ["S2", "S4"]


def test_keep_two(tmp_path: Path) -> None:
    photos = [
        shot(write(tmp_path / f"S{i}.jpg", scene("A"), sub=f"{i}0"), {"sharpness": float(s)})
        for i, s in enumerate([10, 40, 30, 20])
    ]
    verdicts = run(photos, {"keep": 2})
    assert kept(verdicts) == ["S1", "S2"]
    assert verdicts["S0"].reason == "series: alternative to S1"


def test_rank_by_is_lexicographic(tmp_path: Path) -> None:
    scores = {
        "S0": {"eyes_open": 0.0, "sharpness": 900.0},
        "S1": {"eyes_open": 1.0, "sharpness": 100.0},
        "S2": {"eyes_open": 1.0, "sharpness": 200.0},
    }
    photos = [
        shot(write(tmp_path / f"{stem}.jpg", scene("A"), sub=f"{i}0"), s)
        for i, (stem, s) in enumerate(scores.items())
    ]
    assert kept(run(photos)) == ["S2"]
    assert kept(run(photos, {"rank_by": ["sharpness"]})) == ["S0"]
    assert kept(run(photos, {"rank_by": ["sharpness", "eyes_open"]})) == ["S0"]


def test_photos_missing_a_key_rank_last_on_it(tmp_path: Path) -> None:
    photos = [
        shot(
            write(tmp_path / "S0.jpg", scene("A"), sub="00"), {"eyes_open": 1.0, "sharpness": 100.0}
        ),
        shot(write(tmp_path / "S1.jpg", scene("A"), sub="20"), {"sharpness": 300.0}),
        shot(write(tmp_path / "S2.jpg", scene("A"), sub="40"), {"sharpness": 200.0}),
    ]
    # S1 and S2 have no eyes_open: they rank below S0 on it, whatever their sharpness
    assert kept(run(photos)) == ["S0"]
    assert kept(run(photos, {"rank_by": ["sharpness"]})) == ["S1"]


def test_a_partly_missing_rank_key_is_reported(tmp_path: Path) -> None:
    photos = [
        shot(
            write(tmp_path / "S0.jpg", scene("A"), sub="00"), {"eyes_open": 1.0, "sharpness": 100.0}
        ),
        shot(write(tmp_path / "S1.jpg", scene("A"), sub="20"), {"sharpness": 300.0}),
        shot(write(tmp_path / "S2.jpg", scene("A"), sub="40"), {"sharpness": 200.0}),
    ]
    verdicts = run(photos)
    hints = [hint for verdict in verdicts.values() for hint in verdict.hints]
    assert len(hints) == 1
    assert hints[0] == "series: eyes_open missing for S1, S2, ranked last on it"
    assert verdicts["S0"].keep and verdicts["S0"].hints == tuple(hints)  # on the best photo


def test_no_hint_when_every_photo_of_the_moment_is_kept(tmp_path: Path) -> None:
    photos = [
        shot(
            write(tmp_path / "S0.jpg", scene("A"), sub="00"), {"eyes_open": 1.0, "sharpness": 100.0}
        ),
        shot(write(tmp_path / "S1.jpg", scene("A"), sub="20"), {"sharpness": 300.0}),
    ]
    verdicts = run(photos, {"keep": 2})
    assert all(v.keep for v in verdicts.values())
    assert not any(v.hints for v in verdicts.values())


def test_ties_keep_the_earlier_shot(tmp_path: Path) -> None:
    photos = [
        shot(write(tmp_path / "S1.jpg", scene("A"), sub="00"), {"sharpness": 5.0}),
        shot(write(tmp_path / "S2.jpg", scene("A"), sub="50"), {"sharpness": 5.0}),
    ]
    assert kept(run(photos)) == ["S1"]


def test_computes_sharpness_itself_when_no_score_is_available(tmp_path: Path) -> None:
    sharp = scene("A")
    soft = cv2.GaussianBlur(sharp, (0, 0), 3)
    softer = cv2.GaussianBlur(sharp, (0, 0), 6)
    photos = [
        shot(write(tmp_path / "S0.jpg", soft, sub="00")),
        shot(write(tmp_path / "S1.jpg", sharp, sub="20")),
        shot(write(tmp_path / "S2.jpg", softer, sub="40")),
    ]
    verdicts = run(photos)
    assert kept(verdicts) == ["S1"]
    assert (
        verdicts["S1"].scores["sharpness"]
        > verdicts["S0"].scores["sharpness"]
        > verdicts["S2"].scores["sharpness"]
    )


def test_series_scores_are_added(tmp_path: Path) -> None:
    photos = [
        shot(write(tmp_path / "S0.jpg", scene("A"), sub="00"), {"sharpness": 1.0}),
        shot(write(tmp_path / "S1.jpg", scene("A"), sub="20"), {"sharpness": 2.0}),
        shot(
            write(tmp_path / "S2.jpg", scene("B"), taken="2026:01:02 03:10:00"), {"sharpness": 3.0}
        ),
        shot(
            write(tmp_path / "S3.jpg", scene("C"), taken="2026:01:02 03:20:00", sub="00"),
            {"sharpness": 4.0},
        ),
        shot(
            write(tmp_path / "S4.jpg", scene("C"), taken="2026:01:02 03:20:00", sub="30"),
            {"sharpness": 5.0},
        ),
    ]
    verdicts = run(photos)
    assert verdicts["S0"].scores["series_size"] == 2.0 == verdicts["S1"].scores["series_size"]
    assert verdicts["S0"].scores["series_id"] == verdicts["S1"].scores["series_id"] == 1.0
    assert verdicts["S3"].scores["series_id"] == verdicts["S4"].scores["series_id"] == 2.0
    assert "series_id" not in verdicts["S2"].scores  # a lone shot is not a series


def test_photo_without_usable_preview_is_kept_with_a_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nightlab.plugin import PhotoError
    from nightlab.tools import judge_series

    real = judge_series.load_preview

    def flaky(photo: JudgeInput, max_side: int = 1500) -> Any:
        if photo.stem == "S0":
            raise PhotoError("cannot decode")
        return real(photo, max_side)

    monkeypatch.setattr(judge_series, "load_preview", flaky)
    photos = [
        shot(write(tmp_path / "S0.jpg", scene("A"), sub="00")),
        shot(write(tmp_path / "S1.jpg", scene("A"), sub="20"), {"sharpness": 1.0}),
        shot(write(tmp_path / "S2.jpg", scene("A"), sub="40"), {"sharpness": 2.0}),
    ]
    verdicts = run(photos)
    # the hash only splits: S0 has none, so it joins its neighbours by time and ranks last
    assert all(v.scores["series_size"] == 3.0 for v in verdicts.values())
    assert len(kept(verdicts)) == 1 and "S0" not in kept(verdicts)
    assert any("cannot decode" in hint for hint in verdicts["S0"].hints)


def test_empty_batch_and_single_photo(tmp_path: Path) -> None:
    assert run([]) == {}
    only = shot(write(tmp_path / "S1.jpg", scene("A")))
    assert kept(run([only])) == ["S1"]


@pytest.mark.parametrize(
    ("options", "fragment"),
    [
        ({"gap": 1}, "unknown option"),
        ({"gap_seconds": 2}, "renamed to 'moment_seconds'"),
        ({"hash_distance": 4}, "renamed to 'split_hash_distance'"),
        ({"moment_seconds": -1}, "moment_seconds"),
        ({"moment_seconds": "2"}, "moment_seconds"),
        ({"split_hash_distance": 65}, "split_hash_distance"),
        ({"split_hash_distance": 1.5}, "split_hash_distance"),
        ({"keep": 0}, "keep"),
        ({"keep": True}, "keep"),
        ({"rank_by": []}, "rank_by"),
        ({"rank_by": "sharpness"}, "rank_by"),
        ({"rank_by": ["ok", 3]}, "rank_by"),
    ],
)
def test_option_validation(options: dict[str, Any], fragment: str) -> None:
    problems = SeriesJudge().validate_options(options)
    assert problems and any(fragment in p for p in problems)


def test_valid_options() -> None:
    options = {"moment_seconds": 1, "split_hash_distance": 0, "keep": 3, "rank_by": ["sharpness"]}
    assert SeriesJudge().validate_options(options) == []
    assert SeriesJudge().validate_options({}) == []


class FakeHash:
    """Perceptual-hash stand-in: the distance is the absolute difference of the values."""

    def __init__(self, value: int) -> None:
        self.value = value

    def __sub__(self, other: "FakeHash") -> int:
        return abs(self.value - other.value)


def install_fake_hashes(monkeypatch: pytest.MonkeyPatch, values: dict[str, int]) -> None:
    from nightlab.tools import judge_series

    def preview(photo: JudgeInput, max_side: int = 1500) -> Any:
        return np.full((8, 8, 3), values[photo.stem], dtype=np.uint8)

    monkeypatch.setattr(judge_series, "load_preview", preview)
    monkeypatch.setattr(
        judge_series.imagehash, "phash", lambda image: FakeHash(int(np.asarray(image)[0, 0, 0]))
    )


def test_a_scene_that_drifts_away_slowly_stays_one_moment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a subject that moves: every frame differs from the first one a lot, from the previous
    # one only a little; the frames are one moment
    install_fake_hashes(monkeypatch, {"S0": 0, "S1": 8, "S2": 16, "S3": 24})
    photos = [
        shot(write(tmp_path / f"S{i}.jpg", scene("A"), sub=f"{i}0"), {"sharpness": float(i)})
        for i in range(4)
    ]
    verdicts = run(photos)
    assert kept(verdicts) == ["S3"]
    assert verdicts["S0"].reason == "series: alternative to S3"


def test_time_gap_is_still_measured_to_the_previous_shot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_hashes(monkeypatch, {f"S{i}": 0 for i in range(4)})
    photos = [
        shot(
            write(tmp_path / f"S{i}.jpg", scene("A"), taken=f"2026:01:02 03:04:{5 + 2 * i:02d}"),
            {"sharpness": float(i)},
        )
        for i in range(4)
    ]
    assert kept(run(photos, {"moment_seconds": 2})) == ["S3"]  # 2 s steps chain into one series
    assert kept(run(photos, {"moment_seconds": 1})) == ["S0", "S1", "S2", "S3"]


def test_max_span_seconds_caps_the_duration_of_a_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_hashes(monkeypatch, {f"S{i}": 0 for i in range(12)})
    photos = [
        shot(
            write(tmp_path / f"S{i}.jpg", scene("A"), taken=f"2026:01:02 03:04:{5 + i:02d}"),
            {"sharpness": float(i)},
        )
        for i in range(12)
    ]
    # one shot per second for 11 s: the default cap of 10 s from the first shot splits them
    assert kept(run(photos)) == ["S10", "S11"]
    assert kept(run(photos, {"max_span_seconds": 100})) == ["S11"]
    assert len(kept(run(photos, {"max_span_seconds": 3}))) == 3


def test_timestamp_read_failure_means_no_time_and_a_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nightlab.tools import judge_series

    real = judge_series.read_capture_timestamp

    def flaky(paths: Any) -> Any:
        if any(p.stem == "S0" for p in paths):
            raise RuntimeError("corrupt EXIF")
        return real(paths)

    monkeypatch.setattr(judge_series, "read_capture_timestamp", flaky)
    photos = [
        shot(write(tmp_path / "S0.jpg", scene("A"), sub="00"), {"sharpness": 9.0}),
        shot(write(tmp_path / "S1.jpg", scene("A"), sub="20"), {"sharpness": 1.0}),
        shot(write(tmp_path / "S2.jpg", scene("A"), sub="40"), {"sharpness": 2.0}),
    ]
    verdicts = run(photos)
    assert kept(verdicts) == ["S0", "S2"]
    assert any("corrupt EXIF" in hint for hint in verdicts["S0"].hints)


@pytest.mark.parametrize("value", [0, -1, "10", True])
def test_max_span_seconds_validation(value: Any) -> None:
    problems = SeriesJudge().validate_options({"max_span_seconds": value})
    assert problems and any("max_span_seconds" in p for p in problems)


@pytest.mark.parametrize(
    ("old", "new"), [("gap_seconds", "moment_seconds"), ("hash_distance", "split_hash_distance")]
)
def test_removed_options_name_their_replacement(old: str, new: str) -> None:
    problems = SeriesJudge().validate_options({old: 2})
    assert len(problems) == 1 and old in problems[0] and new in problems[0]
    assert "renamed" in problems[0]


def moment(tmp_path: Path, count: int) -> list[JudgeInput]:
    """`count` shots of one scene 0.3 s apart."""
    return [
        shot(write(tmp_path / f"S{i}.jpg", scene("A"), sub=f"{i * 30:02d}"), {"sharpness": i})
        for i in range(1, count + 1)
    ]


def test_old_exiftool_in_auto_mode_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_program(tmp_path, monkeypatch, "exiftool", EXIFTOOL_JSON)
    monkeypatch.setenv("FAKE_VERSION", "12.10")
    photos = moment(tmp_path, 3)
    hints = [h for v in run(photos).values() for h in v.hints]
    assert len(hints) == 1, hints  # one hint per run, not one per photo
    assert "burst" in hints[0] and "12.10 is too old" in hints[0] and "12.38" in hints[0]
    quiet = [h for v in run(photos, {"use_exiftool": "no"}).values() for h in v.hints]
    assert quiet == []  # "no" never runs exiftool, so there is nothing to report


def test_a_new_enough_or_missing_exiftool_gives_no_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    photos = moment(tmp_path, 2)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert [h for v in run(photos).values() for h in v.hints] == []  # not installed: documented
    install_program(tmp_path, monkeypatch, "exiftool", EXIFTOOL_JSON)
    monkeypatch.setenv("FAKE_VERSION", "12.38")
    monkeypatch.setenv("FAKE_ARGS", str(tmp_path / "args"))
    (tmp_path / "burst.json").write_text("[]")
    monkeypatch.setenv("FAKE_JSON", str(tmp_path / "burst.json"))
    assert [h for v in run(photos).values() for h in v.hints] == []

"""Burst information from exiftool (fake script) and its use by the `series` judge."""

import json
from pathlib import Path
from typing import Any

import pytest

from nightlab.plugin import ToolContext
from nightlab.tools.exif import BurstInfo, burst_info, read_burst_info
from nightlab.tools.judge_series import SeriesJudge
from tests.fake_programs import EXIFTOOL_JSON, install_program
from tests.unit.test_judge_series import scene, shot, write


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    paths = {"args": tmp_path / "exiftool-args.txt", "json": tmp_path / "exiftool.json"}
    monkeypatch.setenv("FAKE_ARGS", str(paths["args"]))
    monkeypatch.setenv("FAKE_JSON", str(paths["json"]))
    monkeypatch.setenv("FAKE_MODE", "ok")
    install_program(tmp_path, monkeypatch, "exiftool", EXIFTOOL_JSON)
    return paths


def answer(fake: dict[str, Path], entries: list[dict[str, Any]]) -> None:
    fake["json"].write_text(json.dumps(entries))


def test_reads_uuid_continuous_and_sequence_number(fake: dict[str, Path], tmp_path: Path) -> None:
    a, b, c = (tmp_path / n for n in ("a.ARW", "b.ARW", "c.ARW"))
    answer(
        fake,
        [
            {"SourceFile": str(a), "BurstUUID": "XYZ"},
            {"SourceFile": str(b), "ReleaseMode2": "Continuous - Burst", "SequenceImageNumber": 2},
            {"SourceFile": str(c), "ReleaseMode2": "Normal"},
        ],
    )
    found = read_burst_info([a, b, c])
    assert found[a] == BurstInfo(uuid="XYZ")
    assert found[b] == BurstInfo(continuous=True, sequence_index=2)
    assert found[c] == BurstInfo()
    args = fake["args"].read_text().splitlines()
    assert args[0] == "-json"
    assert args[-3:] == [str(a), str(b), str(c)] and args[-4] == "--"


def test_exiftool_missing_gives_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    assert read_burst_info([tmp_path / "a.ARW"]) == {}


def test_exiftool_failure_or_garbage_gives_nothing(
    fake: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MODE", "fail")
    assert read_burst_info([tmp_path / "a.ARW"]) == {}
    monkeypatch.setenv("FAKE_MODE", "ok")
    fake["json"].write_text("this is not json")
    assert read_burst_info([tmp_path / "a.ARW"]) == {}
    fake["json"].write_text('{"not": "a list"}')
    assert read_burst_info([tmp_path / "a.ARW"]) == {}


def test_burst_info_of_a_photo_prefers_the_raw(tmp_path: Path) -> None:
    raw, jpeg = tmp_path / "a.ARW", tmp_path / "a.JPG"
    infos = {raw: BurstInfo(uuid="R"), jpeg: BurstInfo(uuid="J")}
    assert burst_info([jpeg, raw], infos) == BurstInfo(uuid="R")
    assert burst_info([jpeg], infos) == BurstInfo(uuid="J")
    assert burst_info([tmp_path / "other.ARW"], infos) is None


# ----------------------------------------------------------------------------- series
def burst_shots(tmp_path: Path, gaps: list[int]) -> list[Any]:
    """Shots of one scene; each `gap` seconds after the previous one (first at :00)."""
    shots = []
    second = 0
    for number, gap in enumerate(gaps):
        second += gap
        image = scene("A", textured=True)
        image[:20, :20] = 255 - 40 * number  # slightly different frames
        path = write(tmp_path / f"B{number}.jpg", image, taken=f"2026:01:02 03:04:{second:02d}")
        shots.append(shot(path, {"sharpness": 100.0 - number}))
    return shots


def judge(shots: list[Any], **options: Any) -> dict[str, Any]:
    return dict(SeriesJudge().judge_group(shots, ToolContext(photo_id="", options=options)))


def kept(verdicts: dict[str, Any]) -> list[str]:
    return sorted(stem for stem, v in verdicts.items() if v.keep)


def test_same_burst_id_groups_despite_large_gaps(tmp_path: Path, fake: dict[str, Path]) -> None:
    shots = burst_shots(
        tmp_path, [0, 8, 8, 8]
    )  # 8 s apart: far beyond the 3 s moment and 10 s span
    sources = [s.source_files[0] for s in shots]
    answer(fake, [{"SourceFile": str(p), "BurstUUID": "U1"} for p in sources])
    verdicts = judge(shots)
    assert kept(verdicts) == ["B0"]
    assert verdicts["B3"].reason == "series: alternative to B0"


def test_without_burst_information_the_time_rules_apply(
    tmp_path: Path, fake: dict[str, Path]
) -> None:
    shots = burst_shots(tmp_path, [0, 8, 8, 8])
    answer(fake, [])  # exiftool knows nothing
    assert kept(judge(shots)) == ["B0", "B1", "B2", "B3"]


def test_without_exiftool_the_time_rules_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shots = burst_shots(tmp_path, [0, 8, 8])
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    assert kept(judge(shots)) == ["B0", "B1", "B2"]


def test_consecutive_sequence_numbers_continue_a_burst(
    tmp_path: Path, fake: dict[str, Path]
) -> None:
    shots = burst_shots(tmp_path, [0, 6, 6, 6])
    sources = [s.source_files[0] for s in shots]
    numbers = [0, 1, 2, 0]  # the fourth shot starts a new sequence
    answer(
        fake,
        [
            {"SourceFile": str(p), "ReleaseMode2": "Continuous", "SequenceImageNumber": n}
            for p, n in zip(sources, numbers, strict=True)
        ],
    )
    verdicts = judge(shots)
    assert kept(verdicts) == ["B0", "B3"]


def test_a_burst_does_not_merge_different_scenes(tmp_path: Path, fake: dict[str, Path]) -> None:
    a = shot(write(tmp_path / "X0.jpg", scene("A"), taken="2026:01:02 03:04:00"))
    b = shot(write(tmp_path / "X1.jpg", scene("C"), taken="2026:01:02 03:04:20"))
    answer(fake, [{"SourceFile": str(s.source_files[0]), "BurstUUID": "U"} for s in (a, b)])
    assert kept(judge([a, b], split_hash_distance=12)) == ["X0", "X1"]


def test_use_exiftool_no_never_runs_it(tmp_path: Path, fake: dict[str, Path]) -> None:
    shots = burst_shots(tmp_path, [0, 8])
    answer(fake, [{"SourceFile": str(s.source_files[0]), "BurstUUID": "U"} for s in shots])
    assert kept(judge(shots, use_exiftool="no")) == ["B0", "B1"]
    assert not fake["args"].exists()


def test_option_validation() -> None:
    check = SeriesJudge().validate_options
    assert check({"use_exiftool": "auto"}) == [] and check({"use_exiftool": "no"}) == []
    assert check({"use_exiftool": "yes"}) and check({"use_exiftool": True})

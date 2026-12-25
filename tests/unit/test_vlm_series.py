"""The `vlm_series` group judge: the model picks the best shot of every series."""

import logging
from pathlib import Path
from typing import Any

import pytest

from nightlab import vlm
from nightlab.plugin import JudgeInput, ToolContext
from nightlab.tools.vlm_series import VlmSeriesJudge
from nightlab.vlm import VlmStartError
from tests.unit.test_judge_series import scene, shot, write
from tests.vlm_fakes import FakeServer, FakeTransport, installed, make_runtime


def burst(tmp_path: Path, count: int, scores: dict[str, float] | None = None) -> list[JudgeInput]:
    """`count` near-identical shots a few hundred milliseconds apart (one series)."""
    return [
        shot(
            write(tmp_path / f"S{i + 1}.jpg", scene("A"), sub=f"{i * 10:02d}"),
            dict(scores or {}),
        )
        for i in range(count)
    ]


def best(
    index: int,
    reason: str = "sharpest, eyes open",
    same_scene: bool = True,
    also_keep: list[int] | None = None,
) -> dict[str, Any]:
    answer: dict[str, Any] = {"best": index, "same_scene": same_scene, "reason": reason}
    if also_keep is not None:
        answer["also_keep"] = also_keep
    return answer


def run(
    photos: list[JudgeInput], answers: list[Any], options: dict[str, Any] | None = None
) -> tuple[dict[str, Any], Any, Any]:
    ctx = ToolContext(
        photo_id="", options=dict(options or {}), logger=logging.getLogger("t"), step="cull"
    )
    with installed(answers) as (_runtime, transport, report):
        verdicts = dict(VlmSeriesJudge().judge_group(photos, ctx))
    return verdicts, transport, report


def kept(verdicts: dict[str, Any]) -> list[str]:
    return sorted(stem for stem, v in verdicts.items() if v.keep)


def image_count(payload: dict[str, Any]) -> int:
    return sum(1 for p in payload["messages"][1]["content"] if p["type"] == "image_url")


def test_declaration() -> None:
    tool = VlmSeriesJudge()
    assert tool.name == "vlm_series" and tool.steps == frozenset({"cull"}) and tool.group is True
    assert tool.accepts == frozenset({"raw", "tiff", "jpeg"}) and tool.uses_vlm is True


def test_the_model_chooses_and_the_others_are_alternatives(tmp_path: Path) -> None:
    verdicts, transport, _ = run(burst(tmp_path, 3), [best(2, "eyes open")])
    assert kept(verdicts) == ["S2"]
    assert len(transport.payloads) == 1 and image_count(transport.payloads[0]) == 3
    for stem in ("S1", "S3"):
        assert not verdicts[stem].keep
        assert verdicts[stem].reason == "vlm series: alternative to S2 — eyes open"
    assert verdicts["S2"].scores["series_size"] == 3.0
    assert verdicts["S2"].details["best"] == "S2" and verdicts["S1"].details["best"] == "S2"


def test_images_are_shown_in_time_order(tmp_path: Path) -> None:
    photos = burst(tmp_path, 3)
    _, transport, _ = run(list(reversed(photos)), [best(1)])
    request = transport.payloads[0]
    assert request["response_format"]["json_schema"]["schema"]["properties"]["best"]["maximum"] == 3
    assert request["response_format"]["json_schema"]["name"] == "vlm_series"


def test_large_series_are_decided_as_a_tournament_of_groups_of_four(tmp_path: Path) -> None:
    # 6 shots: [1-4] -> best 3 (S3); [5-6] -> best 2 (S6); final [S3, S6] -> best 2 (S6)
    verdicts, transport, _ = run(
        burst(tmp_path, 6), [best(3, "first"), best(2, "second"), best(2, "final")]
    )
    assert kept(verdicts) == ["S6"]
    assert [image_count(p) for p in transport.payloads] == [4, 2, 2]
    assert verdicts["S1"].reason.endswith("first")  # S1 lost the first question
    assert verdicts["S3"].reason.endswith("final")  # S3 won it, then lost the final
    assert all(not verdicts[s].keep for s in ("S1", "S2", "S3", "S4", "S5"))


def test_keep_two_selects_the_two_best(tmp_path: Path) -> None:
    verdicts, transport, _ = run(
        burst(tmp_path, 4), [best(2, "best"), best(2, "second best")], {"keep": 2}
    )
    # first question over S1..S4 -> S2; second over the rest S1, S3, S4 -> the 2nd of them (S3)
    assert kept(verdicts) == ["S2", "S3"]
    assert [image_count(p) for p in transport.payloads] == [4, 3]
    assert verdicts["S1"].reason == "vlm series: alternative to S2 — lost to S3: second best"


def test_series_of_at_most_keep_photos_and_single_shots_are_not_asked(tmp_path: Path) -> None:
    single = [shot(write(tmp_path / "A.jpg", scene("A")), {})]
    other = [shot(write(tmp_path / "B.jpg", scene("B")), {})]
    verdicts, transport, _ = run(single + other, [best(1)])
    assert kept(verdicts) == ["A", "B"] and transport.payloads == []
    pair, transport2, _ = run(burst(tmp_path, 2), [best(1)], {"keep": 2})
    assert kept(pair) == ["S1", "S2"] and transport2.payloads == []


def test_invalid_choice_is_retried(tmp_path: Path) -> None:
    verdicts, transport, report = run(burst(tmp_path, 3), [best(7), best(1)])
    assert kept(verdicts) == ["S1"] and len(transport.payloads) == 2
    assert report.problems[0].kind == "out_of_range"


def test_vlm_members_report_the_group(tmp_path: Path) -> None:
    verdicts, _, _ = run(burst(tmp_path, 3), [best(2, "eyes open")])
    for stem in ("S1", "S2", "S3"):
        details = verdicts[stem].details
        assert details["group_key"] == "S1" and details["group_kind"] == "series"
        assert details["members"] == ["S1", "S2", "S3"]
        assert details["kept"] == ["S2"] and details["best"] == "S2"
        assert details["reason"] == "eyes open"  # the model's reason stays


def test_vlm_with_another_scene_lists_every_kept_shot_and_the_scene_best(tmp_path: Path) -> None:
    verdicts, _, _ = run(burst(tmp_path, 4), [best(2, "sharp", same_scene=False, also_keep=[4])])
    for stem in ("S1", "S2", "S3", "S4"):
        assert verdicts[stem].details["group_key"] == "S1"
        assert verdicts[stem].details["kept"] == ["S2", "S4"]
    assert verdicts["S1"].details["best"] == "S2" and verdicts["S4"].details["best"] == "S4"


def test_the_fallback_reports_the_group_too(tmp_path: Path) -> None:
    photos = burst(tmp_path, 3)
    for item, value in zip(photos, (1.0, 9.0, 5.0), strict=True):
        object.__setattr__(item, "scores", {"sharpness": value})
    verdicts, _, _ = run(photos, ["x", "y", "z"], {"rank_by": ["sharpness"]})
    for stem in ("S1", "S2", "S3"):
        details = verdicts[stem].details
        assert (details["group_key"], details["group_kind"]) == ("S1", "series")
        assert details["kept"] == ["S2"] and details["best"] == "S2"


def test_a_failing_model_falls_back_to_score_ranking_and_says_so(tmp_path: Path) -> None:
    photos = burst(tmp_path, 3)
    for item, value in zip(photos, (1.0, 9.0, 5.0), strict=True):
        object.__setattr__(item, "scores", {"sharpness": value})
    verdicts, transport, report = run(photos, ["x", "y", "z"], {"rank_by": ["sharpness"]})
    assert kept(verdicts) == ["S2"]
    assert verdicts["S1"].reason == "series: alternative to S2"  # the plain series rule
    assert len(transport.payloads) == 3
    assert report.problems[-1].fallback and "scores" in report.problems[-1].action
    assert report.fallbacks("cull") == 1


def test_the_fallback_ranks_a_photo_without_a_score_last(tmp_path: Path) -> None:
    photos = burst(tmp_path, 3)
    for item, value in zip(photos[1:], (9.0, 5.0), strict=True):  # S1 has no sharpness
        object.__setattr__(item, "scores", {"sharpness": value})
    object.__setattr__(photos[0], "scores", {})
    verdicts, _, _ = run(photos, ["x", "y", "z"], {"rank_by": ["sharpness"]})
    assert kept(verdicts) == ["S2"]
    assert verdicts["S1"].reason == "series: alternative to S2"


def test_the_tournament_falls_back_for_the_whole_series_when_a_round_fails(tmp_path: Path) -> None:
    photos = burst(tmp_path, 6)
    for item in photos:
        object.__setattr__(item, "scores", {"sharpness": float(item.stem[1:])})
    answers = [best(1), "bad", "bad", "bad"]
    verdicts, _, report = run(photos, answers, {"rank_by": ["sharpness"]})
    assert kept(verdicts) == ["S6"]  # the best by score, not what the first round said
    assert report.fallbacks("cull") == 1


def test_start_failure_is_not_swallowed(tmp_path: Path) -> None:
    runtime, _, _, _ = make_runtime(server=FakeServer(FakeTransport(), fail_start="no server"))
    ctx = ToolContext(photo_id="", step="cull")
    with vlm.use_runtime(runtime), pytest.raises(VlmStartError):
        VlmSeriesJudge().judge_group(burst(tmp_path, 3), ctx)


def test_series_options_are_those_of_series_plus_group_size() -> None:
    tool = VlmSeriesJudge()
    assert (
        tool.validate_options({"keep": 1, "moment_seconds": 3, "rank_by": ["vlm_aesthetic"]}) == []
    )
    assert tool.validate_options({"group_size": 3}) == []
    assert any("group_size" in e for e in tool.validate_options({"group_size": 1}))
    assert any("group_size" in e for e in tool.validate_options({"group_size": 9}))
    assert any("unknown option" in e for e in tool.validate_options({"nope": 1}))


# ------------------------------------------------------------ same scene / different scenes
def test_the_question_asks_for_best_same_scene_and_also_keep(tmp_path: Path) -> None:
    _, transport, _ = run(burst(tmp_path, 3), [best(1)])
    schema = transport.payloads[0]["response_format"]["json_schema"]["schema"]
    assert set(schema["properties"]) == {"best", "same_scene", "also_keep", "reason"}
    assert set(schema["required"]) == {"best", "same_scene", "reason"}
    assert schema["properties"]["same_scene"] == {"type": "boolean"}
    keep = schema["properties"]["also_keep"]
    assert keep["type"] == "array" and keep["items"]["minimum"] == 1
    assert keep["items"]["maximum"] == 3 and keep["maxItems"] == 2


def test_the_prompt_explains_scenes_and_is_a_new_version() -> None:
    from nightlab.tools.vlm_series import SCHEMA_VERSION

    prompt = vlm.load_prompt("vlm_series")
    assert prompt.version >= 2 and SCHEMA_VERSION >= 2
    assert "same_scene" in prompt.text and "also_keep" in prompt.text


def test_the_prompt_forbids_photo_numbers_in_the_reason_and_has_a_new_version() -> None:
    prompt = vlm.load_prompt("vlm_series")
    assert prompt.version == 4  # 2 asked for reasons that could cite numbers; 4 asks for English
    assert "do not refer to photos by number or position" in prompt.text
    assert "eyes open, sharper face" in prompt.text


def test_shots_of_another_scene_are_kept(tmp_path: Path) -> None:
    verdicts, _, _ = run(burst(tmp_path, 4), [best(2, "sharp", same_scene=False, also_keep=[4])])
    assert kept(verdicts) == ["S2", "S4"]
    for stem in ("S1", "S3"):
        assert not verdicts[stem].keep and "alternative to S2" in verdicts[stem].reason
    assert verdicts["S4"].details["also_kept"] == ["S4"] and verdicts["S2"].details["best"] == "S2"
    assert verdicts["S2"].details["same_scene"] is False


def test_the_same_scene_ignores_also_keep(tmp_path: Path) -> None:
    verdicts, _, report = run(burst(tmp_path, 4), [best(2, also_keep=[4])])
    assert kept(verdicts) == ["S2"] and report.problems == []
    assert (
        verdicts["S2"].details["same_scene"] is True and verdicts["S2"].details["also_kept"] == []
    )


def test_different_scenes_without_a_list_keep_the_whole_group(tmp_path: Path) -> None:
    verdicts, _, _ = run(burst(tmp_path, 3), [best(1, same_scene=False)])
    assert kept(verdicts) == ["S1", "S2", "S3"]
    verdicts, _, _ = run(burst(tmp_path, 3), [best(1, same_scene=False, also_keep=[])])
    assert kept(verdicts) == ["S1", "S2", "S3"]


def test_an_inconsistent_list_is_asked_again(tmp_path: Path) -> None:
    bad = [
        best(2, same_scene=False, also_keep=[2]),  # the best one cannot be listed again
        best(2, same_scene=False, also_keep=[3, 3]),  # twice the same
    ]
    verdicts, transport, report = run(
        burst(tmp_path, 4), [*bad, best(2, same_scene=False, also_keep=[3])]
    )
    assert len(transport.payloads) == 3 and kept(verdicts) == ["S2", "S3"]
    assert [p.kind for p in report.problems] == ["out_of_range", "out_of_range"]


def test_an_out_of_range_index_is_refused_by_the_schema(tmp_path: Path) -> None:
    _, transport, report = run(
        burst(tmp_path, 3), [best(1, same_scene=False, also_keep=[9]), best(1)]
    )
    assert len(transport.payloads) == 2 and report.problems[0].kind == "out_of_range"


def test_different_scenes_found_in_a_tournament_are_all_kept(tmp_path: Path) -> None:
    # round 1: [S1..S4] -> S3 is best, S4 another scene; [S5, S6] -> S6;
    # final: [S3, S6] -> S6 is best, S3 is another scene
    answers = [
        best(3, "first", same_scene=False, also_keep=[4]),
        best(2, "second"),
        best(2, "final", same_scene=False, also_keep=[1]),
        best(1, "other scene", same_scene=True),  # S4 and S3 are one scene: S4 stays
    ]
    verdicts, transport, _ = run(burst(tmp_path, 6), answers)
    assert [image_count(p) for p in transport.payloads] == [4, 2, 2, 2]
    assert kept(verdicts) == ["S4", "S6"]
    for stem in ("S1", "S2", "S5"):
        assert not verdicts[stem].keep
    assert "alternative to S4" in verdicts["S3"].reason
    assert verdicts["S6"].details["also_kept"] == ["S4"]


def test_keep_two_counts_only_shots_of_the_scene(tmp_path: Path) -> None:
    answers = [
        best(2, "best", same_scene=False, also_keep=[4]),  # S1..S4: S2 is best, S4 another scene
        best(1, "final"),  # [S2, S5]: S2
        best(1, "second best"),  # the rest S1, S3, S5: S1
    ]
    verdicts, transport, _ = run(burst(tmp_path, 5), answers, {"keep": 2})
    assert kept(verdicts) == ["S1", "S2", "S4"]
    assert [image_count(p) for p in transport.payloads] == [4, 2, 3]


def test_a_loser_gets_the_reason_of_the_question_it_lost(tmp_path: Path) -> None:
    # [S1..S4] -> S2 ("sharp"); [S5, S6] -> S6 ("eyes"); final [S2, S6] -> S6 ("final")
    answers = [best(2, "sharp"), best(2, "eyes"), best(2, "final")]
    verdicts, _, _ = run(burst(tmp_path, 6), answers)
    assert verdicts["S2"].reason == "vlm series: alternative to S6 — final"
    for stem in ("S1", "S3", "S4"):
        assert verdicts[stem].reason == "vlm series: alternative to S6 — lost to S2: sharp"
    assert verdicts["S5"].reason == "vlm series: alternative to S6 — eyes"
    assert verdicts["S1"].details["reason"] == "lost to S2: sharp"


def test_keep_two_follows_the_last_defeat_of_a_shot(tmp_path: Path) -> None:
    # first selection: [S1..S4] -> S1; [S5, S6] -> S5; final [S1, S5] -> S1 is best
    # second selection over S2..S6: [S2..S5] -> S2, S5 is another scene; final [S2, S6] -> S2
    answers = [
        best(1, "q1"),
        best(1, "q2"),
        best(1, "final 1"),
        best(1, "q3", same_scene=False, also_keep=[4]),
        best(1, "final 2"),
    ]
    verdicts, _, _ = run(burst(tmp_path, 6), answers, {"keep": 2})
    assert kept(verdicts) == ["S1", "S2", "S5"]
    # S6 lost to S5 first, but the question that decided it was the last one, against S2
    assert verdicts["S6"].reason == "vlm series: alternative to S1 — lost to S2: final 2"
    assert verdicts["S6"].details["best"] == "S1"
    assert verdicts["S3"].reason == "vlm series: alternative to S1 — lost to S2: q3"


# ------------------------------------------------- other scenes are decided among themselves
def test_frames_of_one_other_scene_in_different_groups_keep_only_the_best(tmp_path: Path) -> None:
    """A1..A4 and B1..B3 (S1..S7), groups of four: B1, B2 land in the first group with A1, A2,
    B3 in the second with A3, A4."""
    verdicts, transport, _ = run(
        burst(tmp_path, 7),
        [
            best(2, "A2", same_scene=False, also_keep=[3, 4]),  # [S1..S4]: S3, S4 are B
            best(1, "A3", same_scene=False, also_keep=[3]),  # [S5, S6, S7]: S7 is B, S6 is A
            best(1, "final", same_scene=True),  # [S2, S5]: both A
            best(2, "B2", same_scene=True),  # the pool of other scenes [S3, S4, S7]
        ],
    )
    assert kept(verdicts) == ["S2", "S4"]  # one of each scene
    assert not verdicts["S3"].keep and "alternative to S4" in verdicts["S3"].reason
    assert not verdicts["S7"].keep and "alternative to S4" in verdicts["S7"].reason
    assert len(transport.payloads) == 4 and image_count(transport.payloads[3]) == 3


def test_others_that_never_end_are_cut_off_at_a_depth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nightlab.tools import vlm_series

    assert vlm_series.MAX_OTHER_DEPTH == 2

    def always(payload: dict[str, Any]) -> dict[str, Any]:
        return best(1, "x", same_scene=False, also_keep=list(range(2, image_count(payload) + 1)))

    verdicts, transport, _ = run(burst(tmp_path, 9), [always], {"group_size": 3})
    # the model keeps calling the rest "another scene": the recursion stops and what is left
    # is kept rather than discarded
    assert len(transport.payloads) < 40 and len(kept(verdicts)) >= 2
    monkeypatch.setattr(vlm_series, "MAX_OTHER_DEPTH", 0)
    flat, flat_transport, _ = run(burst(tmp_path, 9), [always], {"group_size": 3})
    assert len(flat_transport.payloads) < len(transport.payloads)
    assert all(v.keep for s, v in flat.items() if s not in ("S1", "S4", "S7"))


def test_all_others_in_different_groups_leave_one_shot(tmp_path: Path) -> None:
    answers = [
        best(1, "A1", same_scene=False, also_keep=[2, 3]),  # [S1, S2, S3]: S2, S3 are B
        best(1, "A2", same_scene=False, also_keep=[2, 3]),  # [S4, S5, S6]: S5, S6 are B
        best(1, "final", same_scene=True),  # [S1, S4]: the same A scene
        best(2, "B", same_scene=True),  # pool [S2, S3, S5]
        best(1, "B final", same_scene=True),  # [S3, S6]
    ]
    verdicts, transport, _ = run(burst(tmp_path, 6), answers, {"group_size": 3})
    assert kept(verdicts) == ["S1", "S3"]
    assert len(transport.payloads) == 5
    for stem in ("S2", "S5", "S6"):
        assert "alternative to S3" in verdicts[stem].reason
    assert verdicts["S2"].reason.endswith("— B")  # S2 lost the pool question, not "B final"
    assert verdicts["S6"].reason.endswith("— B final")


def test_losers_to_a_shot_of_another_scene_name_that_shot(tmp_path: Path) -> None:
    # S1..S4 are one scene (round 1 -> S2), S5..S8 another (round 1 -> S5);
    # final [S2, S5]: S5 is best, S2 is another scene
    answers = [
        best(2, "S2 is sharpest"),
        best(1, "S5 has open eyes"),
        best(2, "final", same_scene=False, also_keep=[1]),
    ]
    verdicts, transport, _ = run(burst(tmp_path, 8), answers)
    assert kept(verdicts) == ["S2", "S5"]  # the selection itself is right and must stay
    assert len(transport.payloads) == 3
    for stem in ("S1", "S3", "S4"):
        assert verdicts[stem].reason == "vlm series: alternative to S2 — S2 is sharpest"
        assert verdicts[stem].details["best"] == "S2"
    for stem in ("S6", "S7", "S8"):
        assert verdicts[stem].reason == "vlm series: alternative to S5 — S5 has open eyes"
        assert verdicts[stem].details["best"] == "S5"
    assert verdicts["S5"].details["also_kept"] == ["S2"]


def test_losers_to_a_shot_that_lost_in_its_own_scene_name_that_scene_best(
    tmp_path: Path,
) -> None:
    # round 1: [S1..S4] -> S3 is best, S4 another scene; [S5, S6] -> S6;
    # final: [S3, S6] -> S6 is best, S3 another scene; the other scenes [S4, S3] -> S4
    answers = [
        best(3, "first", same_scene=False, also_keep=[4]),
        best(2, "second"),
        best(2, "final", same_scene=False, also_keep=[1]),
        best(1, "other scene", same_scene=True),
    ]
    verdicts, _, _ = run(burst(tmp_path, 6), answers)
    assert kept(verdicts) == ["S4", "S6"]  # unchanged selection
    for stem in ("S1", "S2", "S3"):
        assert verdicts[stem].reason == "vlm series: alternative to S4 — other scene"
        assert verdicts[stem].details["best"] == "S4"
    assert verdicts["S5"].reason == "vlm series: alternative to S6 — second"


def test_a_foreign_script_in_the_reason_is_removed(tmp_path: Path) -> None:
    verdicts, _, _ = run(burst(tmp_path, 2), [best(2, "eyes 昏 open")])
    assert verdicts["S1"].reason == "vlm series: alternative to S2 — eyes open"


def test_an_empty_cleaned_reason_leaves_no_dangling_separator(tmp_path: Path) -> None:
    verdicts, _, _ = run(burst(tmp_path, 2), [best(2, "昏昏")])
    assert verdicts["S1"].reason == "vlm series: alternative to S2"

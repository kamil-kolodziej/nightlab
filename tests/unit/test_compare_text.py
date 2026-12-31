"""The text lines of the panels of `nightlab compare`."""

from fractions import Fraction
from typing import Any

import pytest
from exifread.utils import Ratio

from nightlab.compare_text import (
    brightness_line,
    correction_lines,
    photo_lines,
    rejection_lines,
)
from nightlab.tools.exif import Metadata


def texts(lines: list[tuple[str, str]]) -> list[str]:
    return [text for text, _ in lines]


def corrections(applied: Any, hints: list[tuple[str, str, str]] | None = None) -> list[str]:
    rows = [{"photo": "A", "step": s, "tool": t, "text": x} for s, t, x in hints or []]
    return texts(correction_lines(applied, rows))


def test_photo_lines_from_full_metadata() -> None:
    meta = Metadata(
        make="SONY",
        model="ILCE-7M4",
        lens_model="FE 35mm F1.8",
        focal_length=Fraction(35),
        f_number=Fraction(18, 10),
        exposure_time=Fraction(1, 250),
        iso=400,
        exposure_bias=Fraction(-7, 10),
        exposure_program=3,
        metering_mode=5,
        flash=16,
        datetime_original="2026:05:17 14:03:09",
    )
    assert texts(photo_lines(["A.ARW", "A.JPG"], "camera JPEG", meta)) == [
        "A.ARW + A.JPG · shown: camera JPEG",
        "SONY ILCE-7M4 · FE 35mm F1.8",
        "35 mm · f/1.8 · 1/250 s · ISO 400",
        "exposure compensation -0.7 EV · aperture priority · pattern metering · flash did not fire",
        "taken 2026-05-17 14:03:09",
    ]


def test_unknown_values_are_left_out() -> None:
    assert texts(photo_lines(["A.tif"], "TIFF", Metadata())) == ["A.tif · shown: TIFF"]
    meta = Metadata(
        make="Canon",
        model="Canon EOS R6",
        exposure_time=Fraction(2),
        f_number=Fraction(0),
        exposure_program=0,
        metering_mode=255,
        exposure_bias=Fraction(0),
        flash=1,
    )
    assert texts(photo_lines(["A.CR3"], "preview embedded in the RAW", meta)) == [
        "A.CR3 · shown: preview embedded in the RAW",
        "Canon EOS R6",
        "2 s",
        "exposure compensation 0 EV · flash fired",
    ]


def test_brightness_and_rejection() -> None:
    assert brightness_line(117.4, 0.0123, 0.0)[0] == (
        "measured: mean brightness 117/255 · blown 1.2% · black 0%"
    )
    assert texts(rejection_lines("cull", "blur", "blurry (sharpness 3 < 10)")) == [
        "rejected by cull/blur",
        "blurry (sharpness 3 < 10)",
    ]


def basic(**data: Any) -> dict[str, Any]:
    return {"develop": {"basic": {"exposure_gain_ev": 0.42, **data}}}


def test_basic_with_a_lens_profile_and_nlm_denoise() -> None:
    applied = basic(
        denoise={"model": "nlm", "h": 7, "fallback_from": "nind"},
        lens_correction=True,
        lens_profile="FE 35mm F1.8",
        face_weight=0.5,
    )
    assert corrections(applied) == [
        "develop/basic: exposure +0.42 EV · denoise nlm (h 7, instead of nind)",
        "lens correction: FE 35mm F1.8",
    ]


def test_basic_in_an_old_report_and_with_ai_denoise() -> None:
    applied = basic(denoise={"model": "nind", "strength": 0.8}, lens_correction=True)
    assert corrections(applied) == [
        "develop/basic: exposure +0.42 EV · denoise nind (strength 0.8)",
        "lens correction: yes",
    ]


def test_basic_with_a_reason_shows_it_once() -> None:
    reason = "lens correction skipped: focal length unknown"
    applied = basic(lens_correction=False, lens_correction_reason=reason)
    hints = [("develop", "basic", reason), ("develop", "basic", "faces not used for exposure")]
    assert corrections(applied, hints) == [
        "develop/basic: exposure +0.42 EV",
        reason,
        "note: develop/basic: faces not used for exposure",
    ]


def test_basic_with_lens_correction_switched_off() -> None:
    assert corrections(basic(lens_correction=False, denoise={"model": "none"})) == [
        "develop/basic: exposure +0.42 EV · no denoise",
        "lens correction: off",
    ]


def test_vlm_edit_and_vlm_local() -> None:
    applied = {
        "develop": {
            "vlm_edit": {
                "iterations": [
                    {"rationale": "too dark"},
                    {"rationale": "good now"},
                ],
                "total": {"exposure_ev": 0.3, "temperature": -0.1},
            }
        },
        "local": {
            "vlm_local": {
                "regions": [
                    {
                        "region": "sky",
                        "box": [0, 0, 1, 0.4],
                        "mask": "sam",
                        "coverage": 0.231,
                        "exposure_ev": -0.3,
                        "contrast": 0.1,
                        "saturation": 0.0,
                        "temperature": 0.0,
                        "reason": "bright",
                    }
                ]
            }
        },
    }
    assert corrections(applied) == [
        "develop/vlm_edit: 2 rounds, total exposure +0.3 EV, temperature -0.1",
        "last rationale: good now",
        "local/vlm_local: sky (mask sam, coverage 23.1%): exposure -0.3 EV, contrast +0.1",
    ]


def test_vlm_local_without_regions() -> None:
    assert corrections({"local": {"vlm_local": {"regions": []}}}) == ["local/vlm_local: no changes"]


def test_skin_guard_only_when_it_changed_the_temperature() -> None:
    def adjust(before: float, to: float) -> list[str]:
        data = {"contrast": 0.1, "skin_guard": {"scaled_temperature_from": before, "to": to}}
        return corrections({"style": {"adjust": data}})

    assert adjust(0.4, 0.2) == [
        "style/adjust: contrast 0.1",
        "skin guard (style/adjust): temperature +0.4 -> +0.2",
    ]
    assert adjust(0.4, 0.4) == ["style/adjust: contrast 0.1"]


@pytest.mark.parametrize(
    ("kind", "line"),
    [
        ("series", "from a series (best: B)"),
        ("duplicates", "from a group of duplicates (best: B)"),
    ],
)
def test_group_data_of_the_cull_judges(kind: str, line: str) -> None:
    data = {"group_key": "A", "group_kind": kind, "best": "B"}
    assert corrections({"cull": {"series": data}}) == [line]


def test_every_other_tool_gets_a_generic_line_in_pipeline_order() -> None:
    applied = {
        "export": {"jpeg": {"quality": 92, "sharpen": 0.5}},
        "retouch": {"my_plugin": {"on": True, "points": [1, 2], "note": "x"}},
    }
    assert corrections(applied) == [
        "retouch/my_plugin: on yes, points [1, 2], note x",
        "export/jpeg: quality 92, sharpen 0.5",
    ]


def test_nothing_recorded() -> None:
    assert corrections({}) == ["the report has no parameters for this photo"]
    assert corrections({}, [("crop", "level", "horizon not detected")]) == [
        "the report has no parameters for this photo",
        "note: crop/level: horizon not detected",
    ]


@pytest.mark.parametrize(
    ("tool", "data", "line"),
    [
        ("basic", [1, 2], "develop/basic: [1, 2]"),
        ("basic", {"denoise": "nlm"}, "develop/basic: denoise nlm"),
        ("basic", {"exposure_gain_ev": "much"}, "develop/basic: exposure_gain_ev much"),
        ("vlm_edit", {"iterations": 3, "total": {}}, "develop/vlm_edit: iterations 3, total {}"),
        ("vlm_local", {"regions": [1]}, "develop/vlm_local: regions [1]"),
        ("vlm_local", None, "develop/vlm_local: none"),
        ("other", "text", "develop/other: text"),
    ],
)
def test_data_of_an_unexpected_shape_gets_the_generic_line(tool: str, data: Any, line: str) -> None:
    assert corrections({"develop": {tool: data}}) == [line]


def test_a_long_text_is_cut_at_500_characters() -> None:
    (line,) = corrections({"develop": {"other": "x" * 2000}})
    assert len(line) == 500 and line.endswith("...")


@pytest.mark.parametrize(
    "value", [Ratio(1, 0), Ratio(0, 0), Fraction(10**400), Fraction(1, 10**320)]
)
def test_an_impossible_exif_value_is_unknown(value: Fraction) -> None:
    meta = Metadata(
        focal_length=value, f_number=value, exposure_time=value, exposure_bias=value, iso=100
    )
    assert texts(photo_lines(["A.JPG"], "camera JPEG", meta))[1:] == ["ISO 100"]


@pytest.mark.parametrize(
    ("seconds", "shown"),
    [
        (Fraction(1, 8000), "1/8000 s"),
        (Fraction(1, 4), "1/4 s"),
        (Fraction(3, 10), "0.3 s"),
        (Fraction(2, 5), "0.4 s"),
    ],
)
def test_shutter_speed(seconds: Fraction, shown: str) -> None:
    lines = photo_lines(["A.JPG"], "camera JPEG", Metadata(exposure_time=seconds))
    assert texts(lines)[1:] == [shown]


def test_a_number_that_rounds_to_zero_has_no_sign() -> None:
    meta = Metadata(exposure_bias=Fraction(-1, 1000))
    assert texts(photo_lines(["A.JPG"], "camera JPEG", meta))[1:] == ["exposure compensation 0 EV"]
    edit = {"iterations": [], "total": {"exposure_ev": 0.001, "contrast": -0.004}}
    assert corrections({"develop": {"vlm_edit": edit}}) == [
        "develop/vlm_edit: 0 rounds, total no changes"
    ]
    for gain in (0.001, -0.001):
        assert corrections({"develop": {"basic": {"exposure_gain_ev": gain}}})[0] == (
            "develop/basic: exposure 0 EV"
        )


def test_a_skin_guard_change_too_small_to_show_is_left_out() -> None:
    data = {"contrast": 0.1, "skin_guard": {"scaled_temperature_from": 0.2, "to": 0.1999}}
    assert corrections({"style": {"adjust": data}}) == ["style/adjust: contrast 0.1"]


def test_nlm_with_strength_zero_did_not_denoise() -> None:
    applied = basic(denoise={"model": "nlm", "h": 0})
    assert corrections(applied)[0] == "develop/basic: exposure +0.42 EV · no denoise"
    applied = basic(denoise={"model": "nlm", "h": 0, "fallback_from": "nind"})
    assert corrections(applied)[0] == (
        "develop/basic: exposure +0.42 EV · no denoise (instead of nind)"
    )


def test_an_ai_model_that_did_nothing_did_not_denoise() -> None:
    applied = basic(denoise={"model": "nind", "variant": "none", "strength": 0.0})
    assert corrections(applied)[0] == "develop/basic: exposure +0.42 EV · no denoise"

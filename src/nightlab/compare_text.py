"""The text lines of the panels of `nightlab compare`: pure functions of EXIF and report data."""

import json
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from nightlab.steps import STEP_FOLDERS
from nightlab.tools.exif import Metadata

#: A line of a panel and how to draw it: "normal", "dim", "accent" or "bad".
Line = tuple[str, str]

MAX_TEXT = 500

_PROGRAMS = {
    1: "manual",
    2: "program AE",
    3: "aperture priority",
    4: "shutter priority",
    5: "creative program",
    6: "action program",
    7: "portrait mode",
    8: "landscape mode",
}
_METERING = {
    1: "average",
    2: "center-weighted",
    3: "spot",
    4: "multi-spot",
    5: "pattern",
    6: "partial",
}
_GROUPS = {"series": "a series", "duplicates": "a group of duplicates"}
_GROUP_KEYS = {"group_key", "group_kind", "best", "members", "kept"}


def clip(text: str) -> str:
    return text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 3] + "..."


def _lines(rows: Sequence[Line]) -> list[Line]:
    return [(clip(text), style) for text, style in rows if text]


def _num(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _signed(value: float) -> str:
    text = _num(value)
    return "+" + text if value > 0 and text != "0" else text


def _known(value: Fraction | None) -> float | None:
    """An EXIF rational as a number; None for a zero denominator or an impossible size."""
    if value is None or not value.denominator:
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if number == 0 or 1e-6 < abs(number) < 1e9 else None


def _positive(value: Fraction | None) -> float | None:
    number = _known(value)
    return number if number is not None and number > 0 else None


def _join(*parts: str | None) -> str:
    return " · ".join(part for part in parts if part)


def photo_lines(names: Sequence[str], source: str, meta: Metadata) -> list[Line]:
    """The left panel: the files, what is shown and what the camera recorded. Unknown values
    are left out."""
    make, model = meta.make, meta.model
    if make and model and model.lower().startswith(make.split()[0].lower()):
        make = None
    camera = " ".join(part for part in (make, model) if part)
    focal = _positive(meta.focal_length)
    f_number = _positive(meta.f_number)
    seconds = _positive(meta.exposure_time)
    shutter = None
    if seconds is not None:
        shutter = f"1/{round(1 / seconds)} s" if seconds < 0.3 else f"{_num(seconds)} s"
    bias = _known(meta.exposure_bias)
    flash = None
    if meta.flash is not None:
        flash = "flash fired" if meta.flash & 1 else "flash did not fire"
    metering = _METERING.get(meta.metering_mode or 0)
    taken = meta.datetime_original
    return _lines(
        [
            (f"{' + '.join(names)} · shown: {source}", "dim"),
            (_join(camera, meta.lens_model), "normal"),
            (
                _join(
                    f"{_num(focal)} mm" if focal else None,
                    f"f/{_num(f_number)}" if f_number else None,
                    shutter,
                    f"ISO {meta.iso}" if meta.iso else None,
                ),
                "accent",
            ),
            (
                _join(
                    None if bias is None else f"exposure compensation {_signed(bias)} EV",
                    _PROGRAMS.get(meta.exposure_program or 0),
                    f"{metering} metering" if metering else None,
                    flash,
                ),
                "normal",
            ),
            (f"taken {taken.replace(':', '-', 2)}" if taken else "", "dim"),
        ]
    )


def brightness_line(mean: float, blown: float, black: float) -> Line:
    """`mean` of 255; `blown` and `black` as shares of the pixels."""
    return (
        f"measured: mean brightness {mean:.0f}/255 · blown {_num(round(100 * blown, 1))}%"
        f" · black {_num(round(100 * black, 1))}%",
        "normal",
    )


def rejection_lines(step: str, tool: str, reason: str) -> list[Line]:
    return _lines([(f"rejected by {step}/{tool}", "bad"), (reason, "normal")])


# ------------------------------------------------------------------------- corrections
def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError("not a number")
    return float(value)


def _mapping(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("not a table")
    return value


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if value is None:
        return "none"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _generic(label: str, data: Any) -> Line:
    if isinstance(data, dict):
        data = ", ".join(f"{key} {_value(value)}" for key, value in data.items()) or "no values"
    return f"{label}: {_value(data)}", "normal"


def _denoise(denoise: Mapping[str, Any]) -> str:
    model = denoise["model"]
    values = {key: _number(denoise[key]) for key in ("strength", "h") if key in denoise}
    idle = denoise.get("variant") == "none" or (model == "nlm" and values.get("h") == 0)
    done = model != "none" and not idle
    details = [f"{key} {_num(value)}" for key, value in values.items()] if done else []
    if "fallback_from" in denoise:
        details.append(f"instead of {denoise['fallback_from']}")
    text = f"denoise {model}" if done else "no denoise"
    return text + (f" ({', '.join(details)})" if details else "")


def _basic(label: str, data: Mapping[str, Any]) -> list[Line]:
    text = f"exposure {_signed(_number(data['exposure_gain_ev']))} EV"
    if "denoise" in data:
        text += f" · {_denoise(_mapping(data['denoise']))}"
    reason = data.get("lens_correction_reason")
    if data.get("lens_correction") is True:
        lens = f"lens correction: {data.get('lens_profile') or 'yes'}"
    elif isinstance(reason, str):
        lens = reason if reason.startswith("lens correction ") else f"lens correction: {reason}"
    else:
        lens = "lens correction: off"
    return [(f"{label}: {text}", "normal"), (lens, "normal")]


def _adjustments(values: Mapping[str, Any]) -> str:
    parts = []
    for name, value in values.items():
        number = _signed(_number(value))
        if number != "0":
            label = "exposure" if name == "exposure_ev" else name
            parts.append(f"{label} {number}" + (" EV" if name == "exposure_ev" else ""))
    return ", ".join(parts) or "no changes"


def _vlm_edit(label: str, data: Mapping[str, Any]) -> list[Line]:
    iterations = data["iterations"]
    if not isinstance(iterations, list):
        raise TypeError("not a list")
    rounds = f"{len(iterations)} round" + ("" if len(iterations) == 1 else "s")
    lines = [(f"{label}: {rounds}, total {_adjustments(_mapping(data['total']))}", "accent")]
    said = [text for item in iterations if (text := _mapping(item).get("rationale"))]
    if said:
        lines.append((f"last rationale: {said[-1]}", "dim"))
    return lines


def _vlm_local(label: str, data: Mapping[str, Any]) -> list[Line]:
    regions = data["regions"]
    if not isinstance(regions, list):
        raise TypeError("not a list")
    lines = []
    for region in map(_mapping, regions):
        mask = f"mask {region['mask']}"
        if "coverage" in region:
            mask += f", coverage {_num(round(100 * _number(region['coverage']), 1))}%"
        values = {
            name: region[name]
            for name in ("exposure_ev", "contrast", "saturation", "temperature")
            if name in region
        }
        text = f"{label}: {region['region']} ({mask}): {_adjustments(values)}"
        lines.append((text, "normal"))
    return lines or [(f"{label}: no changes", "dim")]


def _tool_lines(step: str, tool: str, data: Any) -> list[Line]:
    label = f"{step}/{tool}"
    lines: list[Line] = []
    guard = data.get("skin_guard") if isinstance(data, dict) else None
    if isinstance(guard, dict):
        data = {key: value for key, value in data.items() if key != "skin_guard"}
    try:
        if tool == "basic":
            lines = _basic(label, _mapping(data))
        elif tool == "vlm_edit":
            lines = _vlm_edit(label, _mapping(data))
        elif tool == "vlm_local":
            lines = _vlm_local(label, _mapping(data))
        elif isinstance(data, dict) and data.get("group_kind") in ("series", "duplicates"):
            group = _GROUPS[data["group_kind"]]
            lines = [(f"from {group} (best: {data['best']})", "normal")]
            if rest := {key: value for key, value in data.items() if key not in _GROUP_KEYS}:
                lines.append(_generic(label, rest))
        elif data != {}:
            lines = [_generic(label, data)]
    except (KeyError, TypeError, ValueError, OverflowError):
        lines = [_generic(label, data)]
    if isinstance(guard, dict):
        try:
            before = _number(guard["scaled_temperature_from"])
            after = _number(guard["to"])
        except (KeyError, TypeError, OverflowError):
            lines.append(_generic(f"skin guard ({label})", guard))
        else:
            if _signed(before) != _signed(after):
                change = f"temperature {_signed(before)} -> {_signed(after)}"
                lines.append((f"skin guard ({label}): {change}", "normal"))
    return lines


def correction_lines(
    applied: Mapping[str, Mapping[str, Any]], hints: Sequence[Mapping[str, str]]
) -> list[Line]:
    """The right panel: what the report says was done to one photo (`applied[step][tool]`),
    steps in pipeline order, then its hints as notes."""
    order = list(STEP_FOLDERS)
    lines: list[Line] = []
    reasons = set()
    for step in sorted(applied, key=lambda s: order.index(s) if s in order else len(order)):
        for tool, data in applied[step].items():
            lines.extend(_tool_lines(step, tool, data))
            if isinstance(data, dict):
                reasons.add(str(data.get("lens_correction_reason")))
    if not lines:
        lines = [("the report has no parameters for this photo", "dim")]
    lines.extend(
        (f"note: {hint['step']}/{hint['tool']}: {hint['text']}", "dim")
        for hint in hints
        if hint["text"] not in reasons
    )
    return _lines(lines)

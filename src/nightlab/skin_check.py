"""The skin check: the colour of the skin of every face of a photo and the thresholds that
were hit.

It is what the owner needs to calibrate the thresholds of the skin guard (issue #16): the
hue and the chroma of every face, before and after the processing, next to the thresholds
that fired, so that the numbers can be compared with the photos.

Two sources:

- the photos themselves (`nightlab skin photo.tif`): the skin is measured and judged against
  the thresholds of the `[skin]` table;
- the report of a job (`nightlab skin --job folder`): what the guard measured and what it
  did, as it was written during the run.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nightlab import faces
from nightlab.photos import supported_files
from nightlab.skin_settings import SkinSettings
from nightlab.tools import skin as guard
from nightlab.tools.imageio import read_image, to_float


@dataclass(frozen=True)
class FaceRow:
    """What is known about the skin of one face."""

    #: the photo (the file name, or the id of the photo in the job)
    photo: str
    #: the face in the photo, counted from the largest one
    face: int
    #: the skin before the processing, when it is known
    before: guard.Skin | None = None
    #: the skin after the processing, when it is known
    after: guard.Skin | None = None
    #: the natural colour the guard aims at
    target: guard.Skin | None = None
    #: is the skin (after the processing) natural?
    natural: bool | None = None
    #: the thresholds that fired, in words
    fired: list[str] = field(default_factory=list)
    #: a short note (no faces, no colour, ...)
    note: str = ""

    def skin(self) -> guard.Skin | None:
        """The skin the row is about: the one after the processing, or the one before."""
        return self.after or self.before


def reasons(skin: guard.Skin, settings: SkinSettings = guard.DEFAULT_SETTINGS) -> list[str]:
    """Which thresholds of the guard `skin` does not keep."""
    fired = []
    if skin.hue < settings.hue_min or skin.hue > settings.hue_max:
        fired.append(f"hue {skin.hue:.0f} outside {settings.hue_min:.0f}-{settings.hue_max:.0f}")
    ceiling = settings.ceiling(skin.hue)
    if skin.chroma > ceiling + settings.tolerance_chroma:
        fired.append(f"chroma {skin.chroma:.3f} above the ceiling {ceiling:.3f}")
    return fired


def check_photo(path: Path, settings: SkinSettings = guard.DEFAULT_SETTINGS) -> list[FaceRow]:
    """The faces of a photo and the colour of their skin."""
    image = to_float(read_image(path))
    if guard.is_monochrome(image, settings):
        return [FaceRow(path.name, 1, natural=None, note="black and white")]
    found = faces.detect(image)
    if not found:
        return [FaceRow(path.name, 1, natural=None, note="no face found")]
    rows = []
    for number, face in enumerate(found[: guard.MAX_FACES], start=1):
        colour = guard.measure(image, face)
        if colour is None:
            rows.append(FaceRow(path.name, number, note="no skin to measure"))
            continue
        rows.append(
            FaceRow(
                path.name,
                number,
                before=colour,
                after=colour,
                natural=guard.is_natural(colour, settings),
                fired=reasons(colour, settings),
            )
        )
    return rows


def check_paths(
    paths: list[Path], settings: SkinSettings = guard.DEFAULT_SETTINGS
) -> list[FaceRow]:
    """The rows of every photo in `paths` (files and folders)."""
    rows: list[FaceRow] = []
    for path in paths:
        if path.is_dir():
            for photo in sorted(supported_files(path)):
                rows += check_photo(photo, settings)
        else:
            rows += check_photo(path, settings)
    return rows


def rows_from_report(path: Path) -> list[FaceRow]:
    """The rows of the skin guard of a job report (`report.json`)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    applied = data.get("last_run", {}).get("applied", {})
    rows: list[FaceRow] = []
    for photo, steps in applied.items():
        for tools in steps.values():
            for data in tools.values():
                guard_data = data.get("skin_guard")
                if not guard_data:
                    continue
                rows += _rows_of(photo, guard_data)
    return rows


def _rows_of(photo: str, data: dict[str, Any]) -> list[FaceRow]:
    before = [_skin(entry) for entry in data.get("before", [])]
    after = [_skin(entry) for entry in data.get("after", [])]
    target = [_skin(entry) for entry in data.get("target", [])]
    corrections = data.get("corrections", [])
    scale = float(data.get("scale", 1.0))
    settings = _settings(data.get("settings"))
    notes = []
    if scale < 1.0:
        notes.append(f"the edit was scaled to {scale:.0%}")
    if corrections:
        notes.append(f"the skin of {len(corrections)} face(s) was pulled back")
    rows = []
    for number, colour in enumerate(after or before, start=1):
        fired: list[str] = []
        natural = None
        if colour is not None:
            fired += reasons(colour, settings)
            natural = guard.is_natural(colour, settings)
        rows.append(
            FaceRow(
                photo,
                number,
                before=before[number - 1] if number <= len(before) else None,
                after=colour,
                target=target[number - 1] if number <= len(target) else None,
                natural=natural,
                fired=fired,
                note="; ".join(notes),
            )
        )
    return rows


def _settings(data: Any) -> SkinSettings:
    """The thresholds of a run, as they were written in the report."""
    if not isinstance(data, dict):
        return guard.DEFAULT_SETTINGS
    defaults = guard.DEFAULT_SETTINGS
    return SkinSettings(
        hue_min=_number(data, "hue_min", defaults.hue_min),
        hue_max=_number(data, "hue_max", defaults.hue_max),
        chroma_max=_number(data, "chroma_max", defaults.chroma_max),
        orange_hue=_number(data, "orange_hue", defaults.orange_hue),
        orange_span=_number(data, "orange_span", defaults.orange_span),
        orange_penalty=_number(data, "orange_penalty", defaults.orange_penalty),
        max_chroma_gain=_number(data, "max_chroma_gain", defaults.max_chroma_gain),
        max_orange_shift=_number(data, "max_orange_shift", defaults.max_orange_shift),
        tolerance_hue=_number(data, "tolerance_hue", defaults.tolerance_hue),
        tolerance_chroma=_number(data, "tolerance_chroma", defaults.tolerance_chroma),
        correct=bool(data.get("correct", defaults.correct)),
        max_correct_hue=_number(data, "max_correct_hue", defaults.max_correct_hue),
        max_correct_chroma=_number(data, "max_correct_chroma", defaults.max_correct_chroma),
        monochrome_chroma=_number(data, "monochrome_chroma", defaults.monochrome_chroma),
    )


def _number(data: dict[str, Any], name: str, default: float) -> float:
    try:
        return float(data[name])
    except (KeyError, TypeError, ValueError):
        return default


def _skin(entry: Any) -> guard.Skin | None:
    if not isinstance(entry, dict) or "hue" not in entry or "chroma" not in entry:
        return None
    return guard.Skin(float(entry["hue"]), float(entry["chroma"]))


def render(rows: list[FaceRow]) -> str:
    """The rows as a table."""
    header = ("photo", "face", "before (hue/chroma)", "after (hue/chroma)", "natural", "thresholds")
    table: list[tuple[str, ...]] = [header]
    for entry in rows:
        table.append(
            (
                entry.photo,
                str(entry.face),
                _pair(entry.before),
                _pair(entry.after),
                "" if entry.natural is None else ("yes" if entry.natural else "no"),
                "; ".join(entry.fired) or entry.note,
            )
        )
    widths = [max(len(line[i]) for line in table) for i in range(len(table[0]))]
    lines = []
    for line in table:
        lines.append("  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)))
    return "\n".join(lines)


def _pair(skin: guard.Skin | None) -> str:
    if skin is None:
        return "-"
    return f"{skin.hue:.1f} / {skin.chroma:.3f}"

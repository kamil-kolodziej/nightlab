"""`nightlab compare`: one before/after sheet per photo of a job, and an index page.

It only reads the job: the originals in `01_import`, the delivered files and the report. What is
collected (`collect`) is separate from how it is laid out (`write_comparison`).
"""

import html
import json
import logging
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any
from urllib.parse import quote

from nightlab.compare_sheet import PICTURE_SIDE, Panel, brightness, compose, picture_of
from nightlab.compare_text import (
    Line,
    brightness_line,
    correction_lines,
    photo_lines,
    rejection_lines,
)
from nightlab.fileops import read_small_file, umask_mode
from nightlab.input_record import InputRecordError, load_record
from nightlab.job import Job
from nightlab.photos import Photo, delivery_key, scan_folder
from nightlab.preview import CameraView, load_camera_view
from nightlab.rejection import read_rejected_section
from nightlab.report import RejectedEntry, clean_last_run, escape_control
from nightlab.tools.exif import read_metadata

log = logging.getLogger(__name__)

INDEX = "index.html"
RECORD = ".nightlab-compare.json"
MAX_RECORD = 64 * 1024 * 1024
NO_RESULT = "no file in the output folder (not finished, waiting at a manual gate or not selected)"
_SOURCES = {
    "jpeg": "camera JPEG",
    "tiff": "TIFF",
    "raw preview": "preview embedded in the RAW",
    "raw decode": "half-size decode of the RAW",
}
_GROUPS = (("done", "Done"), ("rejected", "Rejected"), ("no result", "No result"))


class CompareError(Exception):
    """`compare` cannot run; nothing was written."""


@dataclass(frozen=True)
class ComparedPhoto:
    stem: str
    files: dict[str, Path]  # the originals in 01_import, by kind
    result: dict[str, Path]  # the delivered files, by kind; empty if there is none
    rejection: RejectedEntry | None
    applied: Mapping[str, Mapping[str, Any]]  # by step and tool
    hints: list[dict[str, str]]
    errors: list[str]

    @property
    def group(self) -> str:
        if self.result:
            return "done"
        return "rejected" if self.rejection else "no result"


@dataclass(frozen=True)
class Comparison:
    job: Job
    started: str
    steps: list[tuple[str, str]]  # (step, tool) of the last run
    input: Path | None  # the job's input folder, if it has one
    photos: list[ComparedPhoto]


def collect(job: Job) -> Comparison:
    """Everything `compare` knows about a job; nothing is written."""
    data = json.loads(job.report_path.read_text(encoding="utf-8"))
    section = data["last_run"]
    clean, _ = clean_last_run(section)
    rejected = read_rejected_section(job.report_path)
    delivered: dict[str, Photo] = {}
    for stem, photo in scan_folder(job.output).items():
        delivered[delivery_key(stem)] = photo
    errors: dict[str, list[str]] = {}
    for entry in section.get("errors", []):
        errors.setdefault(entry["photo"], []).append(f"{entry['step']}: {entry['message']}")
    photos = []
    for stem, photo in scan_folder(job.step_dir("import")).items():
        result = delivered.get(delivery_key(stem))
        photos.append(
            ComparedPhoto(
                stem=stem,
                files=photo.files,
                result=result.files if result else {},
                rejection=None if result else rejected.get(stem),
                applied=clean["applied"].get(stem, {}),
                hints=[hint for hint in clean["hints"] if hint["photo"] == stem],
                errors=errors.get(stem, []),
            )
        )
    steps = [(s["step"], s["tool"]) for s in section.get("steps", [])]
    started = str(section.get("started", "unknown"))
    return Comparison(job, started, steps, _input_folder(job), photos)


def _input_folder(job: Job) -> Path | None:
    try:
        record = load_record(job.root)
    except InputRecordError as exc:
        log.warning("%s; the job's input folder is unknown", exc)
        return None
    return record.input if record else None


# -------------------------------------------------------------------------- destination
def _same(one: Path, other: Path) -> bool:
    """Whether two paths are one place: the same real path, or the same file."""
    if os.path.realpath(one) == os.path.realpath(other):
        return True
    try:
        return os.path.samefile(one, other)
    except OSError:
        return False


def _check_destination(comparison: Comparison, dest: Path, needed: list[str]) -> set[str]:
    """Refuse a destination where `compare` could overwrite something that is not its own.
    Returns the files the record of an earlier `compare` there names."""
    output = comparison.job.output
    real = Path(os.path.realpath(dest))
    if any(_same(folder, output) for folder in (real, *real.parents)):
        raise CompareError(f"{dest} is inside the output folder {output}; choose another folder")
    if comparison.input is not None and _same(dest, comparison.input):
        raise CompareError(f"{dest} is the job's input folder, which the next run reads")
    holders = {
        Path(os.path.realpath(path)).parent
        for photo in comparison.photos
        for path in photo.files.values()
    }
    if any(_same(dest, folder) for folder in holders):
        raise CompareError(f"{dest} holds originals of the job; choose another folder")
    if not os.path.lexists(dest):
        return set()
    if not dest.is_dir():
        raise CompareError(f"{dest} is not a folder")
    own = _recorded(dest)
    if own is None:
        if any(dest.iterdir()):
            raise CompareError(
                f"{dest} is not empty and was not made by compare; choose another folder"
            )
        return set()
    for name in needed:
        if name not in own and os.path.lexists(dest / name):
            raise CompareError(
                f"{dest / name} exists and was not written by compare; move it away"
            )
    return own


def _recorded(dest: Path) -> set[str] | None:
    """The files named in the folder's record; None without a valid record."""
    raw = read_small_file(dest / RECORD, MAX_RECORD)
    if raw is None:
        return None
    try:
        data: Any = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or data.get("format") != 1:
        return None
    files = data.get("files")
    if not isinstance(files, list) or not all(isinstance(name, str) for name in files):
        return None
    return set(files)


# ------------------------------------------------------------------------------ writing
def write_comparison(
    comparison: Comparison, dest: Path, on_sheet: Callable[[int, int, str], None]
) -> None:
    """Write the sheets, then `index.html`, into `dest`."""
    drawn = [p for p in comparison.photos if p.group != "no result"]
    names = [f"{photo.stem}.jpg" for photo in drawn]
    own = _check_destination(comparison, dest, [*names, INDEX])
    dest.mkdir(parents=True, exist_ok=True)
    record = json.dumps({"format": 1, "files": sorted(own | {*names, INDEX})})
    _replace(dest, RECORD, lambda handle: handle.write(record.encode()))
    sizes: dict[str, tuple[int, int]] = {}
    for number, (photo, name) in enumerate(zip(drawn, names, strict=True), 1):
        sheet = _sheet(photo)
        _replace(dest, name, lambda handle: sheet.save(handle, format="JPEG", quality=85))
        sizes[photo.stem] = sheet.size
        on_sheet(number, len(drawn), name)
    page = _index(comparison, sizes).encode("utf-8")
    _replace(dest, INDEX, lambda handle: handle.write(page))


def _replace(dest: Path, name: str, write: Callable[[IO[bytes]], object]) -> None:
    """Write `dest/name` through a temporary file; a link at its place is never followed."""
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=dest)
    try:
        os.fchmod(fd, umask_mode())
        with os.fdopen(fd, "wb") as handle:
            write(handle)
        os.replace(tmp_name, dest / name)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _view(files: Mapping[str, Path]) -> CameraView:
    return load_camera_view(files, PICTURE_SIDE)


def _sheet(photo: ComparedPhoto) -> Any:
    sources = [path for path in photo.files.values() if path.is_file()]
    names = [os.path.basename(os.path.realpath(path)) for path in photo.files.values()]
    before = _view(photo.files)
    lines = photo_lines(names, _SOURCES.get(before.source, before.source), read_metadata(sources))
    lines.append(brightness_line(*brightness(before.image)))
    left = Panel("Before: from the camera", picture_of(before.image), lines)

    title: Line = (photo.stem, "normal")
    if photo.rejection:
        title = (f"{photo.stem} · REJECTED", "bad")
        entry = photo.rejection
        reason = rejection_lines(entry.step, entry.tool, entry.reason)
        right = Panel("Rejected", picture_of(before.image, dimmed=True), reason)
    else:
        after = _view(photo.result)
        notes: list[Line] = [(after.path.name, "dim")]
        notes += correction_lines(photo.applied, photo.hints)
        notes.append(brightness_line(*brightness(after.image)))
        right = Panel("After nightlab", picture_of(after.image), notes)
    return compose(title, left, right)


# ------------------------------------------------------------------------------ index page
_PAGE = """<!DOCTYPE html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>{title}</title>
<style>
body {{ background: #111; color: #ddd; font-family: sans-serif; margin: 20px; }}
a {{ color: #ffc450; }}
img {{ max-width: 100%; height: auto; display: block; margin: 8px 0 40px; }}
h3 {{ margin: 0; font-weight: normal; overflow-wrap: anywhere; }}
.bad {{ color: #ff6e6e; }}
</style>
<h1>{title}</h1>
{body}
</html>
"""


def _text(text: str) -> str:
    """Any text of a file name, the EXIF data or the report, safe in the page."""
    return html.escape(escape_control(text))


def _index(comparison: Comparison, sizes: Mapping[str, tuple[int, int]]) -> str:
    groups = {key: [p for p in comparison.photos if p.group == key] for key, _ in _GROUPS}
    steps = " · ".join(f"{step}: {tool}" for step, tool in comparison.steps)
    parts = [
        f"<p>Last run: {_text(comparison.started)}</p>",
        f"<p>{_text(steps)}</p>",
        f"<p>{summary(comparison)}</p>",
    ]
    for key, heading in _GROUPS:
        parts.append(f"<h2>{heading} ({len(groups[key])})</h2>")
        if key == "rejected" and groups[key]:
            parts.append(
                "<p>To restore a photo, move (or copy) one of its files from "
                "<code>_rejected/</code> into the step folder and run again.</p>"
            )
        if key == "no result":
            rows = [
                f"<li>{_text(p.stem)}: {_text('; '.join(p.errors) or NO_RESULT)}</li>"
                for p in groups[key]
            ]
            parts.append(f"<ul>{''.join(rows)}</ul>")
            continue
        for photo in groups[key]:
            why = ""
            if key == "rejected" and (entry := photo.rejection):
                why = f"rejected by {entry.step}/{entry.tool}: {entry.reason}"
            link = quote(os.fsencode(f"{photo.stem}.jpg"), safe="")
            width, height = sizes[photo.stem]
            parts.append(
                f"<h3>{_text(photo.stem)}</h3><div>{_text(why)}</div>"
                f'<a href="{link}"><img src="{link}" alt="{_text(photo.stem)}" loading="lazy" '
                f'width="{width}" height="{height}"></a>'
            )
    title = _text(f"nightlab: before/after · {comparison.job.output.name}")
    return _PAGE.format(title=title, body="\n".join(parts))


def summary(comparison: Comparison) -> str:
    count = {key: sum(p.group == key for p in comparison.photos) for key, _ in _GROUPS}
    return (
        f"{count['done']} done, {count['rejected']} rejected, {count['no result']} without result"
    )

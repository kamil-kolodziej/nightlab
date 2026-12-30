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
from functools import partial
from pathlib import Path
from typing import IO, Any
from urllib.parse import quote

from PIL import Image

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
from nightlab.job import Job, check_step_folder, job_exists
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
    unfinished: str  # a note if the last run did not finish, else ""
    photos: list[ComparedPhoto]


def collect(job: Job) -> Comparison:
    """Everything `compare` knows about a job. Nothing is written and nothing created, so the
    job is not opened with `open_job`."""
    section, rejected = _read_report(job)
    originals: dict[str, Photo] = {}
    if os.path.lexists(job.step_dir("import")):
        folder = check_step_folder(job, job.step_dir("import").name, "compare")
        originals = scan_folder(folder)
    if not originals:
        raise CompareError(f"no photos in 01_import of {job.output} (emptied by `clean`?)")
    clean, _ = clean_last_run(section)
    delivered: dict[str, Photo] = {}
    for stem, photo in scan_folder(job.output).items():
        delivered[delivery_key(stem)] = photo
    errors: dict[str, list[str]] = {}
    for entry in _rows(section.get("errors"), "photo", "step", "message"):
        errors.setdefault(entry["photo"], []).append(f"{entry['step']}: {entry['message']}")
    photos = []
    for stem, photo in originals.items():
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
    unfinished = ""
    stopped = section.get("stopped")
    if stopped or section.get("interrupted"):
        why = f"stopped: {stopped}" if stopped else "interrupted"
        unfinished = f"The last run did not finish ({why}): photos may be missing or unfinished."
        log.warning("%s", unfinished)
    return Comparison(
        job=job,
        started=str(section.get("started", "unknown")),
        steps=[(s["step"], s["tool"]) for s in _rows(section.get("steps"), "step", "tool")],
        input=_input_folder(job),
        unfinished=unfinished,
        photos=photos,
    )


def _read_report(job: Job) -> tuple[dict[str, Any], dict[str, RejectedEntry]]:
    """The `last_run` section and the rejected photos of the job's report."""
    if not job_exists(job.output):
        raise CompareError(f"no nightlab job in {job.output} (missing {job.root.name}/)")
    path = job.report_path
    if not path.is_file():
        raise CompareError(f"no report.json in {job.root}: the job has not finished a run")
    try:
        section = json.loads(path.read_text(encoding="utf-8"))["last_run"]
        if not isinstance(section, dict):
            raise ValueError("last_run is not a table")
        rejected = read_rejected_section(path)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise CompareError(f"{path} cannot be used ({type(exc).__name__}: {exc})") from exc
    return section, rejected


def _rows(value: Any, *keys: str) -> list[dict[str, str]]:
    """The entries of a list in the report that have a text for each of `keys`."""
    if not isinstance(value, list):
        return []
    return [
        row
        for row in value
        if isinstance(row, dict) and all(isinstance(row.get(key), str) for key in keys)
    ]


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
    job = (output, comparison.job.root)  # `.nightlab` may be a link to another disk
    if any(_same(folder, place) for folder in (real, *real.parents) for place in job):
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
            raise CompareError(f"{dest / name} exists and was not written by compare; move it away")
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
    comparison: Comparison, dest: Path, on_sheet: Callable[[int, int, str, list[str]], None]
) -> bool:
    """Write the sheets, then `index.html`, into `dest`. `on_sheet` gets the number and the
    name of each sheet and what of its photo could not be read; False if anything could not."""
    drawn = [p for p in comparison.photos if p.group != "no result"]
    names = [f"{photo.stem}.jpg" for photo in drawn]
    own = _check_destination(comparison, dest, [*names, INDEX])
    dest.mkdir(parents=True, exist_ok=True)
    record = json.dumps({"format": 1, "files": sorted(own | {*names, INDEX})})
    _replace(dest, RECORD, lambda handle: handle.write(record.encode()))
    sizes: dict[str, tuple[int, int]] = {}
    complete = True
    for number, (photo, name) in enumerate(zip(drawn, names, strict=True), 1):
        sheet, problems = _sheet(photo)
        complete = complete and not problems
        _replace(dest, name, partial(sheet.save, format="JPEG", quality=85))
        sizes[photo.stem] = sheet.size
        on_sheet(number, len(drawn), name, problems)
    page = _index(comparison, sizes).encode("utf-8")
    _replace(dest, INDEX, lambda handle: handle.write(page))
    return complete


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


def _view(files: Mapping[str, Path], problems: list[str]) -> CameraView | None:
    """The picture of a photo's files; None, with the reason added to `problems`, if it cannot
    be read."""
    try:
        return load_camera_view(files, PICTURE_SIDE)
    except Exception as exc:  # whatever is wrong with one photo, the others are still made
        problems.append(str(exc))
        return None


def _panel(
    title: str, view: CameraView | None, lines: list[Line], message: str, dimmed: bool = False
) -> Panel:
    if view is None:
        return Panel(title, None, lines, message)
    if not dimmed:  # measured the same way on both sides
        lines = [*lines, brightness_line(*brightness(view.image))]
    return Panel(title, picture_of(view.image, dimmed), lines)


def _lines(make: Callable[[], list[Line]], problems: list[str]) -> list[Line]:
    """The text `make` returns; if it fails, that is a problem of this photo only."""
    try:
        return make()
    except Exception as exc:  # whatever is in one photo's data, the others are still made
        problems.append(str(exc))
        return [(f"details not available: {exc}", "bad")]


def _sheet(photo: ComparedPhoto) -> tuple[Image.Image, list[str]]:
    problems: list[str] = []
    sources = [path for path in photo.files.values() if path.is_file()]
    names = [os.path.basename(os.path.realpath(path)) for path in photo.files.values()]
    before = _view(photo.files, problems)
    missing = "".join(problems)
    shown = _SOURCES.get(before.source, before.source) if before else "nothing"
    lines = _lines(lambda: photo_lines(names, shown, read_metadata(sources)), problems)
    left = _panel("Before: from the camera", before, lines, missing)

    title: Line = (photo.stem, "normal")
    if photo.rejection:
        title = (f"{photo.stem} · REJECTED", "bad")
        entry = photo.rejection
        reason = rejection_lines(entry.step, entry.tool, entry.reason)
        right = _panel("Rejected", before, reason, missing, dimmed=True)
    else:
        unreadable: list[str] = []
        after = _view(photo.result, unreadable)
        problems += unreadable
        notes: list[Line] = [(after.path.name, "dim")] if after else []
        notes += _lines(lambda: correction_lines(photo.applied, photo.hints), problems)
        right = _panel("After nightlab", after, notes, "".join(unreadable))
    return compose(title, left, right), problems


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
    if comparison.unfinished:
        parts.insert(0, f'<p class="bad">{_text(comparison.unfinished)}</p>')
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

"""Before/after comparison of the photos of a job (`nightlab compare`).

For every photo of the job the comparison shows the original (from `01_import`), the
result (the delivered file, or the file the photo was rejected with), what the tools
applied (from `report.json`) and the metadata of the original. The pictures are written as
small JPEG files next to an `index.html` that shows them side by side. Nothing is
uploaded and the page needs no network: it is a folder of files you can open in a browser.
"""

import html
import json
import logging
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from nightlab.job import Job
from nightlab.kinds import kind_of
from nightlab.photos import Photo, scan_folder
from nightlab.preview import load_preview
from nightlab.rejection import REJECTED_DIR
from nightlab.steps import STEPS
from nightlab.tools.base import JudgeInput
from nightlab.tools.external import run_program

log = logging.getLogger(__name__)

#: The steps that own a folder inside `.nightlab/` (the last step writes into the output).
FOLDER_STEPS = STEPS[:-1]

#: The long side of one half of the comparison image.
DEFAULT_SIDE = 800
#: The white band between the two halves of the comparison image, in pixels.
GAP = 8
EXIFTOOL = "exiftool"

#: The metadata the comparison shows (the whole EXIF stays in the file).
INTERESTING_TAGS = (
    "Make",
    "Model",
    "LensModel",
    "LensID",
    "Lens",
    "DateTimeOriginal",
    "CreateDate",
    "ExposureTime",
    "FNumber",
    "ApertureValue",
    "ISOSpeedRatings",
    "ISO",
    "FocalLength",
    "FocalLengthIn35mmFormat",
    "ExposureBiasValue",
    "WhiteBalance",
    "Flash",
    "ExposureProgram",
    "MeteringMode",
    "ColorSpace",
    "Artist",
    "Copyright",
    "ImageWidth",
    "ImageHeight",
)


@dataclass
class PhotoComparison:
    """What the comparison shows for one photo."""

    stem: str
    original: Path | None = None
    result: Path | None = None
    #: the step that rejected the photo (empty when it was kept)
    rejected_by: str = ""
    #: why the photo was rejected
    reason: str = ""
    #: what the tools applied, by step and tool
    applied: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    #: the scores of the tools
    scores: dict[str, float] = field(default_factory=dict)
    #: the hints of the tools
    hints: list[str] = field(default_factory=list)
    #: the metadata of the original
    exif: list[tuple[str, str]] = field(default_factory=list)
    #: the pictures that were written, by name ("original", "result", "compare")
    images: dict[str, str] = field(default_factory=dict)

    @property
    def rejected(self) -> bool:
        return bool(self.rejected_by or self.reason)


def compare(job: Job, target: Path, side: int = DEFAULT_SIDE) -> list[PhotoComparison]:
    """Write the comparison of the job into `target`; returns the photos it shows."""
    target.mkdir(parents=True, exist_ok=True)
    photos_dir = target / "photos"
    report = _read_report(job)
    items = _collect(job, report)
    for item in items:
        _write_images(item, photos_dir, side)
        item.exif = _exif(item.original) if item.original is not None else []
    (target / "index.html").write_text(_page(items), encoding="utf-8")
    return items


# ------------------------------------------------------------------ the report
def _read_report(job: Job) -> dict[str, Any]:
    """The report of the job ({} when it is missing or cannot be read)."""
    path = job.report_path
    if not path.is_file():
        log.warning("the job has no report.json; the comparison has no data of the tools")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("the report.json of the job cannot be read (%s)", exc)
        return {}
    return data if isinstance(data, dict) else {}


# ------------------------------------------------------------------- the photos
def _collect(job: Job, report: dict[str, Any]) -> list[PhotoComparison]:
    """Every photo of the job: the imported ones, the delivered ones and the rejected ones."""
    imported = scan_folder(job.step_dir("import"))
    delivered = scan_folder(job.output)
    folders = {step: scan_folder(job.step_dir(step)) for step in FOLDER_STEPS}
    rejected_folders = {
        step: scan_folder(job.step_dir(step) / REJECTED_DIR) for step in FOLDER_STEPS[1:]
    }
    last_run = report.get("last_run")
    last_run = last_run if isinstance(last_run, dict) else {}
    rejected = report.get("rejected")
    rejected = rejected if isinstance(rejected, dict) else {}
    applied = last_run.get("applied")
    applied = applied if isinstance(applied, dict) else {}
    scores = last_run.get("scores")
    scores = scores if isinstance(scores, dict) else {}
    hints = last_run.get("hints")
    hints = hints if isinstance(hints, list) else []

    stems = sorted(set(imported) | set(delivered) | set(rejected))
    items: list[PhotoComparison] = []
    for stem in stems:
        entry = rejected.get(stem)
        entry = entry if isinstance(entry, dict) else {}
        item = PhotoComparison(stem=stem)
        source = imported.get(stem)
        item.original = source.working_file if source is not None else None
        item.result = _result(job, stem, folders, rejected_folders, delivered)
        item.rejected_by = str(entry.get("step", ""))
        item.reason = str(entry.get("reason", ""))
        item.applied = _of_photo(applied.get(stem))
        item.scores = _of_scores(scores.get(stem))
        item.hints = [
            str(hint.get("text", ""))
            for hint in hints
            if isinstance(hint, dict) and str(hint.get("photo", "")) == stem
        ]
        items.append(item)
    return items


def _result(
    job: Job,
    stem: str,
    folders: dict[str, dict[str, Photo]],
    rejected_folders: dict[str, dict[str, Photo]],
    delivered: dict[str, Photo],
) -> Path | None:
    """The file the job has for the photo: the delivered one, the rejected one or the last."""
    photo = delivered.get(stem)
    if photo is not None:
        return photo.working_file
    for step in reversed(FOLDER_STEPS):
        found = folders[step].get(stem)
        if found is not None:
            return found.working_file
    for step in reversed(FOLDER_STEPS[1:]):
        found = rejected_folders[step].get(stem)
        if found is not None:
            return found.working_file
    return None


def _of_photo(value: Any) -> dict[str, dict[str, dict[str, Any]]]:
    if not isinstance(value, dict):
        return {}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for step, tools in value.items():
        if not isinstance(tools, dict):
            continue
        out[str(step)] = {str(tool): data for tool, data in tools.items() if isinstance(data, dict)}
    return out


def _of_scores(value: Any) -> dict[str, float]:
    if not isinstance(value, dict):
        return {}
    return {
        str(name): float(score)
        for name, score in value.items()
        if isinstance(score, int | float) and not isinstance(score, bool)
    }


# ------------------------------------------------------------------- the pictures
def _write_images(item: PhotoComparison, photos_dir: Path, side: int) -> None:
    """The original, the result and the two of them side by side."""
    folder = photos_dir / item.stem
    folder.mkdir(parents=True, exist_ok=True)
    original = _preview(item.original, item.stem, side)
    result = _preview(item.result, item.stem, side)
    if original is not None:
        _write_jpeg(folder / "original.jpg", original)
        item.images["original"] = f"photos/{item.stem}/original.jpg"
    if result is not None:
        _write_jpeg(folder / "result.jpg", result)
        item.images["result"] = f"photos/{item.stem}/result.jpg"
    if original is not None and result is not None:
        _write_jpeg(folder / "compare.jpg", _side_by_side(original, result))
        item.images["compare"] = f"photos/{item.stem}/compare.jpg"


def _preview(path: Path | None, stem: str, side: int) -> NDArray[Any] | None:
    """A small upright picture of the file (None when it cannot be read)."""
    if path is None:
        return None
    try:
        return load_preview(
            JudgeInput(
                stem=stem,
                working_file=path,
                kind=kind_of(path) or "",
                source_files=[path],
                scores={},
            ),
            max_side=side,
        )
    except Exception as exc:
        log.warning("%s: no picture of %s (%s)", stem, path.name, exc)
        return None


def _write_jpeg(path: Path, image: NDArray[Any]) -> None:
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        log.warning("the picture %s could not be written", path.name)
        return
    path.write_bytes(buffer.tobytes())


def _side_by_side(left: NDArray[Any], right: NDArray[Any]) -> NDArray[Any]:
    """The two pictures next to each other, on one row."""
    height = max(left.shape[0], right.shape[0])
    gap = np.full((height, GAP, 3), 255, np.uint8)
    return np.hstack([_padded(left, height), gap, _padded(right, height)])


def _padded(image: NDArray[Any], height: int) -> NDArray[Any]:
    if image.shape[0] == height:
        return image
    extra = np.zeros((height - image.shape[0], image.shape[1], 3), np.uint8)
    return np.vstack([image, extra])


# -------------------------------------------------------------------- the EXIF
def _exif(path: Path) -> list[tuple[str, str]]:
    """The metadata of the original: the tags of the file that interest the comparison."""
    tags = _exiftool_tags(path) if kind_of(path) == "raw" else _exifread_tags(path)
    return sorted(tags)


def _exifread_tags(path: Path) -> list[tuple[str, str]]:
    """The tags exifread reads (JPEG, TIFF)."""
    import exifread  # a dependency of nightlab

    try:
        with path.open("rb") as handle:
            tags = exifread.process_file(handle, details=False)
    except Exception as exc:
        log.debug("the metadata of %s cannot be read: %s", path.name, exc)
        return []
    out: list[tuple[str, str]] = []
    for key, value in tags.items():
        name = str(key).split(" ")[-1]
        if name not in INTERESTING_TAGS:
            continue
        out.append((str(key), _scalar(value)))
    return out


def _exiftool_tags(path: Path) -> list[tuple[str, str]]:
    """The tags exiftool reads (a RAW file needs it)."""
    if shutil.which(EXIFTOOL) is None:
        log.info("exiftool is not installed; the metadata of the RAW files is not shown")
        return []
    args = [EXIFTOOL, "-json", "-n", *INTERESTING_TAGS, str(path)]
    try:
        result = run_program(args, timeout=120)
    except Exception as exc:
        log.warning("exiftool cannot read %s: %s", path.name, exc)
        return []
    if result.returncode != 0:
        log.warning("exiftool failed on %s: %s", path.name, result.error_text)
        return []
    try:
        data = json.loads(result.stdout)
    except ValueError:
        log.warning("exiftool wrote something unexpected for %s", path.name)
        return []
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        return []
    return [(str(key), _scalar(value)) for key, value in data[0].items() if value not in (None, "")]


# ----------------------------------------------------------------- the page
def _page(items: list[PhotoComparison]) -> str:
    """The `index.html` of the comparison."""
    rejected = [item for item in items if item.rejected]
    kept = len(items) - len(rejected)
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        "<title>nightlab comparison</title>",
        f"<style>{_STYLE}</style></head><body>",
        "<h1>nightlab comparison</h1>",
        f'<p class="summary">{len(items)} photo(s): {kept} kept, {len(rejected)} rejected. '
        f"Written on {html.escape(datetime.now().astimezone().strftime('%Y-%m-%d %H:%M'))}.</p>",
    ]
    if rejected:
        parts.append('<h2>Rejected</h2><ul class="rejected">')
        for item in rejected:
            reason = f": {item.reason}" if item.reason else ""
            why = html.escape(f"{item.rejected_by}{reason}")
            parts.append(
                f'<li><a href="#photo-{html.escape(item.stem)}">{html.escape(item.stem)}</a>'
                f' <span class="why">({why})</span></li>'
            )
        parts.append("</ul>")
    parts.append("<h2>Photos</h2>")
    for item in items:
        parts.append(_photo_html(item))
    parts.append("</body></html>")
    return "\n".join(parts)


def _photo_html(item: PhotoComparison) -> str:
    stem = html.escape(item.stem)
    parts = [f'<section class="photo" id="photo-{stem}">', f"<h3>{stem}</h3>"]
    if item.rejected:
        parts.append(
            f'<p class="rejected-note">rejected in {html.escape(item.rejected_by)}: '
            f"{html.escape(item.reason)}</p>"
        )
    if "compare" in item.images:
        parts.append(
            f'<img class="compare" src="{html.escape(item.images["compare"])}" '
            f'alt="original and result of {stem}">'
        )
    else:
        halves = []
        for name in ("original", "result"):
            if name in item.images:
                halves.append(
                    f'<figure><img src="{html.escape(item.images[name])}" alt="{name} of {stem}">'
                    f"<figcaption>{name}</figcaption></figure>"
                )
        parts.append(f'<div class="halves">{"".join(halves)}</div>')
    corrections = _describe_applied(item.applied)
    if corrections:
        parts.append("<h4>What the tools applied</h4>")
        parts.append(f"<pre>{html.escape(chr(10).join(corrections))}</pre>")
    if item.scores:
        parts.append('<h4>Scores</h4><ul class="scores">')
        for name, score in sorted(item.scores.items()):
            parts.append(f"<li>{html.escape(name)}: {score:.4g}</li>")
        parts.append("</ul>")
    if item.hints:
        parts.append('<h4>Hints</h4><ul class="hints">')
        for hint in item.hints:
            parts.append(f"<li>{html.escape(hint)}</li>")
        parts.append("</ul>")
    if item.exif:
        parts.append('<h4>Metadata of the original</h4><table class="exif">')
        for key, value in item.exif:
            parts.append(f"<tr><td>{html.escape(key)}</td><td>{html.escape(value)}</td></tr>")
        parts.append("</table>")
    parts.append("</section>")
    return "\n".join(parts)


def _describe_applied(applied: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    """What the tools applied, as readable lines."""
    lines: list[str] = []
    for step, tools in applied.items():
        lines.append(f"{step}:")
        for tool, data in tools.items():
            lines.append(f"  {tool}:")
            for line in _describe(data, "", 2):
                lines.append(line)
    return lines


def _describe(data: Any, name: str = "", indent: int = 0) -> list[str]:
    """The data as readable lines: `key: value`, nested keys indented."""
    pad = "  " * indent
    if isinstance(data, dict):
        if not data:
            return [f"{pad}{name}: (empty)"] if name else []
        lines: list[str] = []
        for key, value in data.items():
            lines.extend(_describe(value, str(key), indent))
        return lines
    if isinstance(data, list):
        if not data:
            return [f"{pad}{name}: (empty)"] if name else []
        if all(not isinstance(item, dict | list) for item in data):
            return [f"{pad}{name}: " + ", ".join(_scalar(item) for item in data)]
        lines = [f"{pad}{name}:"] if name else []
        for item in data:
            lines.extend(f"{pad}  - {line.strip()}" for line in _describe(item, "", indent + 1))
        return lines
    return [f"{pad}{name}: {_scalar(data)}"] if name else [f"{pad}{_scalar(data)}"]


def _scalar(value: Any) -> str:
    """A value as a short text."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, bytes):
        return f"{len(value)} bytes"
    return str(value)


_STYLE = """
body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 1400px; color: #222; }
h1 { font-size: 1.6rem; }
h2 { font-size: 1.2rem; margin-top: 2rem; }
h3 { font-size: 1.05rem; margin: 2rem 0 0.5rem; }
h4 { font-size: 0.95rem; margin: 1rem 0 0.3rem; color: #555; }
.summary { color: #555; }
.photo { border-top: 1px solid #ddd; padding-top: 1rem; margin-top: 1rem; }
img.compare { max-width: 100%; height: auto; border: 1px solid #ccc; }
.halves { display: flex; gap: 1rem; flex-wrap: wrap; }
.halves figure { margin: 0; }
.halves img { max-width: 48%; height: auto; border: 1px solid #ccc; }
figcaption { font-size: 0.85rem; color: #555; }
pre { background: #f6f6f6; padding: 0.6rem 0.8rem; overflow-x: auto; font-size: 0.85rem; }
ul.scores, ul.hints { margin: 0; padding-left: 1.2rem; font-size: 0.9rem; }
table.exif { border-collapse: collapse; font-size: 0.85rem; }
table.exif td { border: 1px solid #ddd; padding: 0.15rem 0.5rem; }
ul.rejected { font-size: 0.9rem; }
.rejected-note { color: #a33; font-weight: 600; }
.why { color: #555; }
"""

"""The review page: the owner looks at the photos and decides which ones stay.

A small server on the loopback address shows the photos of the selection step: a small
picture of every photo, what the judges said about it and three buttons (keep, reject,
undo). Every click is written into `<job>/.nightlab/selection.json` at once, so the next run
of nightlab reads the decisions even when the server is stopped right away.

Nothing leaves the machine: the server listens on `127.0.0.1` only, the page is plain HTML
without any script and the pictures are the ones of the job.
"""

import html
import http.server
import logging
import socket
import threading
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
from numpy.typing import NDArray

from nightlab.job import Job, job_lock
from nightlab.kinds import kind_of
from nightlab.photos import Photo, scan_folder
from nightlab.preview import load_preview
from nightlab.rejection import REJECTED_DIR, read_rejected_section
from nightlab.selection import KEEP, REJECT, SELECTION_FILE, Selection
from nightlab.steps import SELECTION_STEPS, STEP_FOLDERS
from nightlab.tools.base import JudgeInput

log = logging.getLogger(__name__)

#: The port of the review server (127.0.0.1 only).
DEFAULT_PORT = 8765
#: The long side of the picture the page shows.
PREVIEW_SIDE = 640
#: The states a photo can be in on the page.
WAITING = "waiting"
REJECTED = "rejected"


@dataclass
class ReviewItem:
    """One photo of the review page."""

    stem: str
    state: str = WAITING
    reason: str = ""
    tool: str = ""
    scores: dict[str, float] = field(default_factory=dict)
    decision: str = ""
    file: Path | None = None
    #: the files the picture is read from (the camera JPEG of a RAW, the developed file)
    sources: list[Path] = field(default_factory=list)


def selection_step(job: Job) -> str:
    """The selection step of the job (the one where the owner decides)."""
    for step in SELECTION_STEPS:
        if job.step_dir(step).is_dir():
            return step
    return "cull"


def collect(job: Job, step: str) -> list[ReviewItem]:
    """The photos the owner has to decide about.

    They are the photos of the job that are not delivered yet: the ones that wait in the
    pipeline and the ones a judge has rejected. The picture of a photo is the most
    advanced file of it (the developed one), so that the owner sees the photo as it looks
    now and not as the camera saw it.
    """
    delivered = set(scan_folder(job.output))
    photos = _photos_of(job)
    rejected = read_rejected_section(job.report_path)
    try:
        scores = _scores(job)
    except Exception as exc:  # a damaged report must not break the review
        log.warning("the scores of the report cannot be read (%s)", exc)
        scores = {}
    selection = Selection.load(job.root / SELECTION_FILE)
    files = _files_of(job, set(photos))
    items: list[ReviewItem] = []
    for stem, photo in sorted(photos.items()):
        if stem in delivered:
            continue
        entry = rejected.get(stem)
        file, sources = files.get(stem, (photo.working_file, list(photo.files.values())))
        item = ReviewItem(
            stem=stem,
            state=REJECTED if entry is not None else WAITING,
            reason=entry.reason if entry is not None else "",
            tool=entry.tool if entry is not None else "",
            scores=dict(scores.get(stem, {})),
            decision=selection.get(stem),
            file=file,
            sources=sources,
        )
        items.append(item)
    return items


def _photos_of(job: Job) -> dict[str, Photo]:
    """Every photo of the job, by stem (the imported ones and the ones in the pipeline)."""
    photos = dict(scan_folder(job.step_dir("import")))
    for name in STEP_FOLDERS.values():
        for stem, photo in scan_folder(job.root / name).items():
            photos.setdefault(stem, photo)
    return photos


def _files_of(job: Job, stems: set[str]) -> dict[str, tuple[Path, list[Path]]]:
    """The file to show and the files to read the picture from, for every photo.

    The most advanced file of the photo wins (the developed one, not the original), so
    that the owner sees the photo as it looks now. The camera JPEG of a RAW is read for
    the picture when it is there: it is easier and much faster than the RAW itself.
    """
    found: dict[str, tuple[Path, list[Path]]] = {}
    names = list(STEP_FOLDERS.values())
    folders = [job.root / name for name in reversed(names)]
    folders += [job.root / name / REJECTED_DIR for name in reversed(names)]
    for folder in folders:
        for stem, photo in scan_folder(folder).items():
            if stem not in stems:
                continue
            if stem not in found:
                found[stem] = (photo.working_file, [])
            sources = found[stem][1]
            for path in photo.files.values():
                if path not in sources:
                    sources.append(path)
    return found


def _scores(job: Job) -> dict[str, dict[str, float]]:
    """The scores of the last run, by photo."""
    try:
        from nightlab.report import read_last_run

        last = read_last_run(job.report_path)
    except Exception:
        return {}
    scores = last.get("scores")
    if not isinstance(scores, dict):
        return {}
    return {
        stem: {str(k): float(v) for k, v in values.items() if isinstance(values, dict)}
        for stem, values in scores.items()
        if isinstance(stem, str) and isinstance(values, dict)
    }


def _preview(item: ReviewItem) -> NDArray[Any] | None:
    """A small upright picture of the photo (None when it cannot be read)."""
    path = item.file
    if path is None:
        return None
    sources = item.sources or [path]
    try:
        return load_preview(
            JudgeInput(
                stem=item.stem,
                working_file=path,
                kind=kind_of(path) or "",
                source_files=list(sources),
                scores={},
            ),
            max_side=PREVIEW_SIDE,
        )
    except Exception as exc:
        log.warning("%s: no picture (%s)", item.stem, exc)
        return None


def _jpeg(image: NDArray[Any]) -> bytes | None:
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buffer.tobytes() if ok else None


# ----------------------------------------------------------------------- the page
_STYLE = """
body { font: 15px/1.5 system-ui, sans-serif; margin: 0; background: #14161a; color: #e8e8e8; }
header { padding: 12px 20px; background: #1d2026; position: sticky; top: 0;
         border-bottom: 1px solid #2c3038; }
h1 { font-size: 18px; margin: 0 0 4px; }
p { margin: 4px 0; color: #a8adb6; }
.item { display: flex; gap: 16px; padding: 12px 20px; border-bottom: 1px solid #24272d;
        align-items: flex-start; }
.item img { max-height: 220px; border-radius: 4px; background: #000; }
.meta { min-width: 240px; }
.name { font-weight: 600; }
.state { font-size: 13px; color: #a8adb6; }
.state.rejected { color: #e0a06a; }
.state.kept { color: #86c98b; }
form { margin-top: 8px; }
button { font: inherit; padding: 4px 12px; margin-right: 6px; border-radius: 4px;
         border: 1px solid #3a3f48; background: #262a31; color: #e8e8e8; cursor: pointer; }
button.keep { border-color: #3f6b45; }
button.reject { border-color: #7a4a3a; }
button[aria-pressed="true"] { background: #3a4657; border-color: #6d8bb5; }
"""


def _page(items: list[ReviewItem], step: str) -> str:
    """The review page (plain HTML, no script)."""
    parts = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>nightlab review</title>",
        f"<style>{_STYLE}</style></head><body>",
        "<header><h1>nightlab review</h1>",
        f"<p>Step <b>{html.escape(step)}</b>: {len(items)} photo(s). "
        "Choose <b>keep</b> or <b>reject</b> for every photo; the choice is saved at once "
        "and the next <b>nightlab run</b> follows it.</p></header>",
    ]
    for item in items:
        parts.append(_item_html(item))
    parts.append("</body></html>")
    return "\n".join(parts)


def _item_html(item: ReviewItem) -> str:
    """One photo with its state and the three buttons."""
    state = item.state
    if item.decision:
        state = "kept" if item.decision == KEEP else "rejected by the owner"
    reason = item.reason
    if item.decision:
        reason = f"the owner decided: {item.decision}"
    scores = ", ".join(f"{name}: {value:g}" for name, value in sorted(item.scores.items()))
    buttons = []
    for choice, label in ((KEEP, "keep"), (REJECT, "reject"), ("", "undo")):
        pressed = "true" if item.decision == choice and choice else "false"
        buttons.append(
            f'<button class="{choice}" name="choice" value="{choice}" '
            f'aria-pressed="{pressed}">{label}</button>'
        )
    picture = (
        f'<img src="/photo/{html.escape(item.stem)}" alt="{html.escape(item.stem)}">'
        if item.file is not None
        else "<p>no picture</p>"
    )
    return (
        f'<div class="item">{picture}<div class="meta">'
        f'<div class="name">{html.escape(item.stem)}</div>'
        f'<div class="state {html.escape(state)}">{html.escape(state)}'
        + (f": {html.escape(reason)}" if reason else "")
        + "</div>"
        + (f'<div class="state">{html.escape(scores)}</div>' if scores else "")
        + '<form method="post" action="/decide">'
        + f'<input type="hidden" name="photo" value="{html.escape(item.stem)}">'
        + "".join(buttons)
        + "</form></div></div>"
    )


# ----------------------------------------------------------------------- the server
class _Handler(http.server.BaseHTTPRequestHandler):
    """The requests of the review page."""

    server_version = "nightlab-review"

    def log_message(self, format: str, *args: Any) -> None:  # the name of the base class
        log.debug("review: " + format, *args)

    # ------------------------------------------------------------------- helpers
    def _send(self, code: int, body: bytes, kind: str = "text/html; charset=utf-8") -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _state(self) -> "_State":
        state: _State = self.server.state  # type: ignore[attr-defined]
        return state

    # --------------------------------------------------------------------- GET
    def do_GET(self) -> None:  # the name of the base class
        state = self._state()
        path = urllib.parse.urlsplit(self.path).path
        if path in ("/", "/index.html"):
            body = _page(state.items(), state.step).encode("utf-8")
            self._send(200, body)
            return
        if path.startswith("/photo/"):
            stem = urllib.parse.unquote(path[len("/photo/") :])
            picture = state.picture(stem)
            if picture is None:
                self._send(404, b"no picture")
                return
            self._send(200, picture, "image/jpeg")
            return
        self._send(404, b"not found")

    # -------------------------------------------------------------------- POST
    def do_POST(self) -> None:  # the name of the base class
        state = self._state()
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length > 64 * 1024:
            self._send(400, b"too long")
            return
        form = urllib.parse.parse_qs(self.rfile.read(length).decode("utf-8", "replace"))
        stem = (form.get("photo") or [""])[0]
        choice = (form.get("choice") or [""])[0]
        if not state.known(stem):
            self._send(400, b"unknown photo")
            return
        try:
            state.decide(stem, choice)
        except ValueError:
            self._send(400, b"unknown choice")
            return
        self.send_response(303)
        self.send_header("Location", "/")
        self.send_header("Content-Length", "0")
        self.end_headers()


class _State:
    """What the review server shows and remembers."""

    def __init__(self, job: Job, step: str) -> None:
        self.job = job
        self.step = step
        self.selection = Selection.load(job.root / SELECTION_FILE)
        # the lock of the job is taken only while the folders are read and while a decision
        # is written: the owner may keep the page open and run nightlab at the same time
        with job_lock(job):
            self._items: list[ReviewItem] = collect(job, step)
        self._pictures: dict[str, bytes | None] = {}
        self._lock = threading.Lock()

    def items(self) -> list[ReviewItem]:
        """The photos of the page (with the decisions of the owner)."""
        for item in self._items:
            item.decision = self.selection.get(item.stem)
        return self._items

    def known(self, stem: str) -> bool:
        """Is this one of the photos of the page?"""
        return any(item.stem == stem for item in self._items)

    def picture(self, stem: str) -> bytes | None:
        """The small picture of a photo (None when it cannot be made)."""
        with self._lock:
            if stem in self._pictures:
                return self._pictures[stem]
        item = next((i for i in self._items if i.stem == stem), None)
        image = _preview(item) if item is not None else None
        data = _jpeg(image) if image is not None else None
        with self._lock:
            self._pictures[stem] = data
        return data

    def decide(self, stem: str, choice: str) -> None:
        """Remember the decision of the owner and write it into the file."""
        with self._lock, job_lock(self.job):
            self.selection.set(stem, choice)
            self.selection.save()
        log.info("%s: the owner decided %s", stem, choice or "nothing")


class ReviewServer(http.server.HTTPServer):
    """The review server (on the loopback address only)."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], job: Job, step: str) -> None:
        self.state = _State(job, step)
        super().__init__(address, _Handler)

    @property
    def url(self) -> str:
        host = str(self.server_address[0])
        port = int(self.server_address[1])
        return f"http://{host}:{port}/"


def serve(job: Job, step: str, port: int = DEFAULT_PORT) -> None:
    """Show the review page until the user stops it (Ctrl-C)."""
    try:
        server = ReviewServer(("127.0.0.1", port), job, step)
    except OSError as exc:
        raise ReviewError(f"the review server cannot listen on port {port}: {exc}") from exc
    print(f"nightlab review: {server.url}")
    print("Choose keep or reject for every photo; the choice is saved at once.")
    print("Stop the server with Ctrl-C.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nnightlab review: stopped")
    finally:
        server.server_close()


def free_port() -> int:
    """A free port on the loopback address."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class ReviewError(Exception):
    """The review page cannot be shown."""

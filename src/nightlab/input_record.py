"""The job's input folder and the input files it has already handled.

The record is `.nightlab/input.json`: the absolute input folder given at job creation (None if
the import step reads no folder) and the names of the input files the job has handled, i.e.
imported, or skipped because their photo was already in the job. Every run imports the files of
the input folder whose names are not listed (see `nightlab.job.import_new_photos`), so a photo
is never imported twice, also after `clean`, which keeps the record. The record is written
atomically and read like `published.json` (never through a symlink, never a special file).
"""

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nightlab.tools.base import umask_mode
from nightlab.vlm.safeio import read_small_file

FORMAT = 1
RECORD_FILE = "input.json"
#: 64 MiB: room for far more file names than any job has
MAX_RECORD = 64 * 1024 * 1024


class InputRecordError(Exception):
    """The record exists but cannot be used."""


@dataclass
class InputRecord:
    input: Path | None
    files: set[str] = field(default_factory=set)


def load_record(root: Path) -> InputRecord | None:
    """The record of the job in `root` (`.nightlab/`); None if there is none (a job of
    nightlab 0.4.1 or earlier). Raises `InputRecordError` if it exists but cannot be used."""
    path = root / RECORD_FILE
    if not os.path.lexists(path):
        return None
    problem = f"{path} cannot be used"
    raw = read_small_file(path, MAX_RECORD)
    if raw is None:
        raise InputRecordError(f"{problem} (not a regular file of at most {MAX_RECORD} bytes)")
    try:
        data: Any = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise InputRecordError(f"{problem} (not valid JSON)") from exc
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise InputRecordError(f"{problem} (unknown format)")
    folder, files = data.get("input"), data.get("files")
    if not (folder is None or isinstance(folder, str)) or not isinstance(files, list):
        raise InputRecordError(f"{problem} (unknown format)")
    if not all(isinstance(name, str) for name in files):
        raise InputRecordError(f"{problem} (unknown format)")
    return InputRecord(None if folder is None else Path(folder), set(files))


def save_record(root: Path, record: InputRecord) -> None:
    """Write the record atomically (a symlink at its place is replaced, never written through)."""
    data = {
        "format": FORMAT,
        "input": None if record.input is None else str(record.input),
        "files": sorted(record.files),
    }
    fd, tmp_name = tempfile.mkstemp(prefix=".input-", dir=root)
    try:
        os.fchmod(fd, umask_mode())
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        os.replace(tmp_name, root / RECORD_FILE)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise

"""The `_rejected/` state folders: where judges put photos they rejected."""

import contextlib
import json
import math
import os
import secrets
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from nightlab.report import RejectedEntry
from nightlab.tools.base import PhotoError

REJECTED_DIR = "_rejected"


def rejected_folder(step_dir: Path) -> Path:
    return step_dir / REJECTED_DIR


def publish_rejected(step_dir: Path, stem: str, files: Iterable[Path]) -> None:
    """Link `files` (by real path) into `<step_dir>/_rejected/`, named `<stem><suffix>`.

    Every link is created under a temporary name in `step_dir` and renamed into place, so a
    link is either complete or absent. An existing link of the same name is replaced. If
    anything fails, the links created by this call are removed again.
    """
    target = rejected_folder(step_dir)
    if target.is_symlink():
        raise PhotoError(f"refusing to write into {target}: it is a symlink")
    target.mkdir(exist_ok=True)
    created: list[Path] = []
    try:
        for source in files:
            destination = target / f"{stem}{source.suffix}"
            existed = os.path.lexists(destination)
            if existed and not os.path.islink(destination):
                raise PhotoError(
                    f"refusing to overwrite {destination.name} in {REJECTED_DIR}/: "
                    "it is a real file (move it away first)"
                )
            tmp = step_dir / f".tmp-reject-{secrets.token_hex(6)}"
            os.symlink(os.path.realpath(source), tmp)
            try:
                os.replace(tmp, destination)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            if not existed:
                created.append(destination)
    except BaseException:
        for link in created:  # never leave a photo half rejected
            link.unlink(missing_ok=True)
        raise


def read_rejected_section(report_path: Path) -> dict[str, RejectedEntry]:
    """The `rejected` section of a report file; {} if the file does not exist or is an older
    format without that section. Raises OSError/ValueError/KeyError/TypeError/AttributeError
    if the file exists but cannot be understood."""
    if not report_path.is_file():
        return {}
    data = json.loads(report_path.read_text(encoding="utf-8"))
    section = data.get("rejected", {}) if isinstance(data, dict) else None
    if not isinstance(section, dict):
        raise ValueError("unexpected structure")
    return {
        stem: RejectedEntry(
            photo=stem,
            step=str(raw["step"]),
            tool=str(raw["tool"]),
            reason=str(raw["reason"]),
            scores=_finite_scores(raw.get("scores", {})),
            since=str(raw.get("since", "")),
        )
        for stem, raw in section.items()
    }


def _finite_scores(raw: dict[str, object]) -> dict[str, float]:
    """The finite numeric scores of a stored entry (anything else is dropped)."""
    scores: dict[str, float] = {}
    for key, value in raw.items():
        try:
            number = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(number):
            scores[str(key)] = number
    return scores


def unknown_rejection(stem: str, step: str, link: Path) -> RejectedEntry:
    """An entry for a rejected photo the report knows nothing about (time: the link's mtime)."""
    since = ""
    with contextlib.suppress(OSError):
        stamp = datetime.fromtimestamp(link.lstat().st_mtime).astimezone()
        since = stamp.isoformat(timespec="seconds")
    return RejectedEntry(stem, step, "unknown", "unknown (report lost)", {}, since)

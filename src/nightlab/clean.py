"""Removing things from a job: `nightlab clean` (empty the step folders, drop the VLM cache)
with the check that asks the user to confirm it, and the sweep of leftovers of interrupted
runs, which `run` does before every run."""

import contextlib
import logging
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path

from nightlab.config import PipelineConfig
from nightlab.engine import run
from nightlab.job import (
    PUBLISHED_FILE,
    Job,
    JobError,
    check_step_folder,
    remove_entry,
)
from nightlab.photos import delivery_key, scan_folder
from nightlab.registry import Registry
from nightlab.rejection import REJECTED_DIR
from nightlab.steps import README_NAME, STEP_FOLDERS
from nightlab.vlm.server import kill_stale_server

log = logging.getLogger(__name__)

VLM_PID_FILE = "vlm-server.pid"


class CleanAborted(JobError):
    """`clean` was not confirmed; nothing was deleted."""


def needs_confirmation(job: Job, config: PipelineConfig | None, registry: Registry) -> list[str]:
    """Reasons why cleaning should be confirmed by the user (empty list: safe).

    Without a usable `config` the number of waiting photos is unknown and only the
    regular-files check is done.
    """
    reasons: list[str] = []
    if config is not None:
        report = run(job, config, registry, dry_run=True)
        waiting = sum(s.waiting or 0 for s in report.steps)
        if waiting:
            reasons.append(
                f"{waiting} photo(s) are waiting at a manual gate and will drop out of the job"
            )
    import_dir = job.step_dir("import")
    regular = [
        p.name
        for p in import_dir.iterdir()
        if not p.is_symlink() and p.is_file() and not p.name.startswith(".")
    ]
    if regular:
        reasons.append(
            f"{len(regular)} regular file(s) in {STEP_FOLDERS['import']} (not symlinks); "
            "they may be your only copy of the originals"
        )
    reasons.extend(_unsaved_edit_reasons(job))
    return reasons


def _unsaved_edit_reasons(job: Job) -> list[str]:
    """Real files in step folders 02-08 and their `_rejected/` folders whose photo has not
    been delivered: hand-edited files, materialised copies, restored originals. Cleaning
    would delete them, and they may be the only copy of an edit."""
    delivered = {delivery_key(stem) for stem in scan_folder(job.output)}
    found: dict[str, int] = {}
    for step, name in STEP_FOLDERS.items():
        if step == "import":
            continue
        for folder in (job.root / name, job.root / name / REJECTED_DIR):
            if not folder.is_dir() or folder.is_symlink():
                continue
            for entry in folder.iterdir():
                if entry.name.startswith(".") or entry.name == README_NAME:
                    continue
                if (
                    entry.is_symlink()
                    or not entry.is_file()
                    or delivery_key(entry.stem) in delivered
                ):
                    continue
                label = f"{name}/{REJECTED_DIR}" if folder.name == REJECTED_DIR else name
                found[label] = found.get(label, 0) + 1
    if not found:
        return []
    total = sum(found.values())
    where = ", ".join(f"{label} ({count})" for label, count in sorted(found.items()))
    return [
        f"{total} real file(s) of photos that are not delivered yet in {where} (not symlinks); "
        "they may be your only copy of an edit"
    ]


def clean_job(
    job: Job,
    reasons: list[str],
    assume_yes: bool,
    confirm: Callable[[list[str]], bool] | None,
) -> int:
    """Empty all step folders. Returns the number of removed top-level entries.

    If `reasons` is non-empty the user must confirm: `assume_yes`, or `confirm` returning True.
    Without either (non-interactive) the clean is aborted before anything is deleted.
    """
    if reasons and not assume_yes and (confirm is None or not confirm(reasons)):
        raise CleanAborted(
            "clean aborted: confirmation required (use --yes): " + "; ".join(reasons)
        )

    folders = [check_step_folder(job, name, "clean") for name in STEP_FOLDERS.values()]

    removed = 0
    for folder in folders:
        for entry in sorted(folder.iterdir()):
            remove_entry(entry, folder)
            removed += 1
    _remove_vlm_cache(job)
    for name in (VLM_PID_FILE, "vlm-server.log", "vlm-server.log.1", PUBLISHED_FILE):
        with contextlib.suppress(OSError):
            (job.root / name).unlink(missing_ok=True)  # a symlink is removed, not followed
    log.info("clean: removed %d entr(ies)", removed)
    return removed


def _remove_vlm_cache(job: Job) -> None:
    """Remove the model-answer cache (a symlink is removed itself, never followed)."""
    cache = job.vlm_cache_path
    if cache.is_symlink() or cache.is_file():
        cache.unlink()
    elif cache.is_dir():
        shutil.rmtree(cache)


#: Names of the temporary entries nightlab creates (prefix + the random suffix of
#: `tempfile.mkstemp`/`mkdtemp` or `secrets.token_hex`). Nothing else is ever swept.
_TEMP_SUFFIX = r"[a-z0-9_]{8}"
_STEP_TEMP = re.compile(
    rf"\.tmp-{_TEMP_SUFFIX}|\.tmp-materialise-{_TEMP_SUFFIX}|\.tmp-reject-[0-9a-f]{{12}}"
)
_ROOT_TEMP = re.compile(
    rf"\.tmp-deliver-{_TEMP_SUFFIX}|\.report-{_TEMP_SUFFIX}|\.published-{_TEMP_SUFFIX}"
    rf"|\.input-{_TEMP_SUFFIX}"
)
_OUTPUT_TEMP = re.compile(rf"\.nightlab\.tmp-{_TEMP_SUFFIX}|\.tmp-deliver-{_TEMP_SUFFIX}")


def sweep_stale(job: Job) -> int:
    """Remove leftovers of interrupted runs, strictly by name pattern, never via symlinks.

    Only the exact temporary names nightlab creates match (see the patterns above):
    - `.nightlab/`: `.tmp-deliver-*`, `.report-*`, `.published-*`, `.input-*`
    - each step folder: `.tmp-*`, `.tmp-materialise-*`, `.tmp-reject-*`
    - output root: `.nightlab.tmp-*`, `.tmp-deliver-*`
    A user's own files that merely start with such a prefix are left alone.
    """
    removed = _sweep(job.root, _ROOT_TEMP)
    if kill_stale_server(job.root / VLM_PID_FILE):
        log.warning("stopped a llama-server left behind by an earlier run")
    cache = job.vlm_cache_path
    if cache.is_dir() and not cache.is_symlink():
        removed += _sweep(cache, _STEP_TEMP)
    for name in STEP_FOLDERS.values():
        folder = job.root / name
        if folder.is_dir() and not folder.is_symlink():
            removed += _sweep(folder, _STEP_TEMP)
    removed += _sweep(job.output, _OUTPUT_TEMP)
    if removed:
        log.info("removed %d stale temporary entr(ies)", removed)
    return removed


def _sweep(folder: Path, pattern: re.Pattern[str]) -> int:
    removed = 0
    with os.scandir(folder) as it:
        entries = list(it)
    for entry in entries:
        if not pattern.fullmatch(entry.name):
            continue
        path = Path(entry.path)
        if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
            path.unlink(missing_ok=True)
        else:
            shutil.rmtree(path, ignore_errors=True)
        removed += 1
    return removed

"""Cleaning a job: `nightlab clean` (empty the step folders, drop the VLM cache) and the
check that asks the user to confirm it."""

import contextlib
import logging
import shutil
from collections.abc import Callable

from nightlab.config import PipelineConfig
from nightlab.engine import run
from nightlab.job import (
    PUBLISHED_FILE,
    VLM_PID_FILE,
    Job,
    JobError,
    check_step_folder,
    remove_entry,
)
from nightlab.photos import scan_folder
from nightlab.registry import Registry
from nightlab.rejection import REJECTED_DIR
from nightlab.steps import README_NAME, STEP_FOLDERS

log = logging.getLogger(__name__)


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
    delivered = set(scan_folder(job.output))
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
                if entry.is_symlink() or not entry.is_file() or entry.stem in delivered:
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

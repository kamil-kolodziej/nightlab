"""Job layout: creation, opening and cleaning."""

import contextlib
import fcntl
import logging
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nightlab import storage
from nightlab.config import PipelineConfig
from nightlab.input_record import InputRecord, InputRecordError, load_record, save_record
from nightlab.photos import scan_folder, supported_files
from nightlab.registry import Registry
from nightlab.rejection import REJECTED_DIR
from nightlab.steps import README_NAME, STEP_FOLDERS
from nightlab.tools.base import ToolContext
from nightlab.vlm.server import kill_stale_server

log = logging.getLogger(__name__)

NIGHTLAB_DIR = ".nightlab"
VLM_CACHE_DIR = "vlm-cache"
VLM_PID_FILE = "vlm-server.pid"
#: What nightlab itself wrote into the step folders (see `nightlab.published`).
PUBLISHED_FILE = "published.json"


class JobError(Exception):
    """A problem with a job (creation, missing job, bad input)."""


@dataclass(frozen=True)
class Job:
    """An output folder containing a `.nightlab/` directory."""

    output: Path

    @property
    def root(self) -> Path:
        return self.output / NIGHTLAB_DIR

    def step_dir(self, step: str) -> Path:
        return self.root / STEP_FOLDERS[step]

    @property
    def config_path(self) -> Path:
        return self.root / "pipeline.toml"

    @property
    def report_path(self) -> Path:
        return self.root / "report.json"

    @property
    def log_path(self) -> Path:
        return self.root / "run.log"

    @property
    def vlm_cache_path(self) -> Path:
        return self.root / VLM_CACHE_DIR


def job_exists(output: Path) -> bool:
    return (output / NIGHTLAB_DIR).is_dir()


def open_job(output: Path) -> Job:
    """Open an existing job."""
    if not job_exists(output):
        raise JobError(f"no nightlab job in {output} (missing {NIGHTLAB_DIR}/)")
    job = Job(output)
    for name in STEP_FOLDERS.values():
        folder = job.root / name
        if not folder.exists() and not folder.is_symlink():
            log.warning("step folder %s was missing; recreated it", name)
            folder.mkdir()
        else:
            _check_step_folder(job, name, "open the job")
    return job


def _check_step_folder(job: Job, name: str, action: str) -> Path:
    """The step folder `name` of `job`, refused unless it is a regular folder inside the job."""
    folder = job.root / name
    if folder.is_symlink() or not folder.is_dir():
        raise JobError(f"refusing to {action}: {folder} is not a regular folder")
    if Path(os.path.realpath(folder)) != Path(os.path.realpath(job.root)) / name:
        raise JobError(f"refusing to {action}: {folder} resolves outside the job")
    return folder


def create_job(
    output: Path,
    input_dir: Path | None,
    config_path: Path,
    config: PipelineConfig,
    registry: Registry,
) -> Job:
    """Create a new job atomically: build in a temp folder, then rename to `.nightlab`."""
    if job_exists(output):
        raise JobError(f"a job already exists in {output}")
    import_name = config.steps["import"].tools[0] if config.steps["import"].tools else None
    tool = registry.get("import", import_name) if import_name else None

    check_import_input(tool, import_name, input_dir)

    output.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f"{NIGHTLAB_DIR}.tmp-", dir=output))
    try:
        for folder in STEP_FOLDERS.values():
            (tmp / folder).mkdir()
        shutil.copyfile(config_path, tmp / "pipeline.toml")
        record = InputRecord(None)
        if tool is not None and tool.needs_input and input_dir is not None:
            record = InputRecord(input_dir, {p.name for p in supported_files(input_dir)})
        save_record(tmp, record)
        if tool is not None and import_name is not None and input_dir is not None:
            if getattr(tool, "copies_files", False):
                need = sum(p.stat().st_size for p in supported_files(input_dir))
                storage.check_free_space(tmp, config.storage.min_free_gb, need)
            ctx = ToolContext(photo_id="", options=dict(config.options.get(import_name, {})))
            import_dir = tmp / STEP_FOLDERS["import"]
            try:
                if record.input is not None and getattr(tool, "imports_selected", False):
                    # exactly the recorded files: one added since the listing waits for a run
                    created = tool.run_import(input_dir, import_dir, ctx, only=record.files)
                else:
                    created = tool.run_import(input_dir, import_dir, ctx)
            except OSError as exc:
                if storage.is_out_of_space(exc):
                    raise storage.DiskSpaceError(
                        f"not enough disk space while copying the input: {exc}"
                    ) from exc
                raise
            log.info("imported %d file(s) with %r", len(created), import_name)
        os.rename(tmp, output / NIGHTLAB_DIR)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return Job(output)


def check_import_input(tool: Any, import_name: str | None, input_dir: Path | None) -> None:
    """Validate the input folder for an import tool (raises JobError)."""
    if tool is None or not tool.needs_input:
        return
    if input_dir is None:
        raise JobError(f"import tool {import_name!r} needs an input folder (use --input)")
    if not input_dir.is_dir():
        raise JobError(f"input folder {input_dir} does not exist or is not a folder")
    ambiguous = [stem for stem, photo in scan_folder(input_dir).items() if photo.ambiguous]
    if ambiguous:
        raise JobError(
            "input contains several files of the same kind for: "
            + ", ".join(ambiguous)
            + " (e.g. A.ARW and A.DNG); resolve and retry"
        )


def import_new_photos(
    job: Job,
    input_dir: Path | None,
    config: PipelineConfig,
    registry: Registry,
    dry_run: bool = False,
) -> set[str] | None:
    """Import the files added to the job's input folder since it last looked (see
    `nightlab.input_record`); with `dry_run` nothing is written.

    Returns the stems of the photos imported (their names in the import folder; with `dry_run`
    the input stems of the photos that would be), or None if the import step reads no input
    folder. `input_dir` (`--input`) may only repeat the job's folder.
    """
    tools = config.steps["import"].tools
    import_name = tools[0] if tools else None
    tool = registry.get("import", import_name) if import_name else None
    if import_name is None or tool is None or not tool.needs_input:
        if input_dir is not None:
            log.warning("--input is ignored: the import step of this job reads no input folder")
        return None
    try:
        record = load_record(job.root)
    except InputRecordError as exc:
        log.warning("%s; no new photos are imported until it is fixed or deleted", exc)
        return set()
    if record is None or record.input is None:
        return _adopt_input(job, record, input_dir, dry_run)
    folder = record.input
    if input_dir is not None and os.path.realpath(input_dir) != os.path.realpath(folder):
        log.warning("--input %s is ignored: this job reads its input from %s", input_dir, folder)
    if os.path.realpath(folder) == os.path.realpath(job.output):
        log.warning("the input folder is the output folder; no new photos are imported")
        return set()
    if not folder.is_dir():
        log.warning("input folder %s is missing; no new photos are imported", folder)
        return set()
    if not getattr(tool, "imports_selected", False):
        log.warning("import tool %r cannot import only new files; none are imported", import_name)
        return set()

    known_stems = {Path(name).stem for name in record.files}
    added = [p for p in supported_files(folder) if p.name not in record.files]
    _refuse_case_variants(added, record.files)
    for path in added:
        if path.stem in known_stems:
            log.warning(
                "%s: photo %s is already in the job; this new file is not imported",
                path.name,
                path.stem,
            )
    fresh = [p for p in added if p.stem not in known_stems]
    stems = {p.stem for p in fresh}
    ambiguous = sorted(
        stem for stem, photo in scan_folder(folder).items() if photo.ambiguous and stem in stems
    )
    if ambiguous:
        raise JobError(
            "input contains several files of the same kind for: "
            + ", ".join(ambiguous)
            + " (e.g. A.ARW and A.DNG); resolve and retry"
        )
    if dry_run or not added:
        return stems
    created: list[Path] = []
    if fresh:
        created = _import_files(job, tool, import_name, folder, fresh, config)
    record.files |= {p.name for p in added}
    save_record(job.root, record)
    return {p.stem for p in created}  # an entry already in the import folder is not counted


def _refuse_case_variants(added: list[Path], known: set[str]) -> None:
    """Raise `JobError` if a new file's stem differs from the stem of a file the job already
    has only in letter case (`img_1.ARW` after `IMG_1.JPG`), as at job creation.

    The input names are compared, also with `rename = "date"`: the record keeps input names,
    and the import folder may have been emptied by `clean`.
    """
    spelling: dict[str, str] = {}
    for name in sorted(known):
        spelling.setdefault(Path(name).stem.casefold(), name)
    exact = {Path(name).stem for name in known}
    clashes = sorted(
        f"{path.name} vs {spelling[path.stem.casefold()]}"
        for path in added
        if path.stem not in exact and path.stem.casefold() in spelling
    )
    if clashes:
        raise JobError(
            "new input files differ only in letter case from photos already in the job: "
            + ", ".join(clashes)
            + " (on a case-insensitive disk such as NTFS or exFAT they would be one name);"
            " rename them and retry"
        )


def _adopt_input(
    job: Job, record: InputRecord | None, input_dir: Path | None, dry_run: bool
) -> set[str]:
    """A job that does not know its input folder (made by nightlab 0.4.1 or earlier) learns it
    from `--input`; the files in it now count as handled, so only later ones are imported."""
    if input_dir is None:
        log.warning(
            "this job does not know its input folder (it was created by an older nightlab); "
            "run it once with --input IN to import the photos added to IN from then on"
        )
        return set()
    if not input_dir.is_dir():
        raise JobError(f"input folder {input_dir} does not exist or is not a folder")
    handled = {p.name for p in supported_files(input_dir)}
    log.warning(
        "this job now reads its input from %s; the %d file(s) in it now count as imported, "
        "only files added from now on are imported",
        input_dir,
        len(handled),
    )
    if not dry_run:
        known = record.files if record is not None else set()
        save_record(job.root, InputRecord(input_dir, known | handled))
    return set()


def _import_files(
    job: Job,
    tool: Any,
    import_name: str,
    folder: Path,
    files: list[Path],
    config: PipelineConfig,
) -> list[Path]:
    """Import `files` of `folder` and return the created entries; on any failure remove what
    this import created."""
    import_dir = job.step_dir("import")
    if getattr(tool, "copies_files", False):
        need = sum(p.stat().st_size for p in files)
        storage.check_free_space(job.root, config.storage.min_free_gb, need)
    ctx = ToolContext(photo_id="", options=dict(config.options.get(import_name, {})))
    before = set(os.listdir(import_dir))
    try:
        created = tool.run_import(folder, import_dir, ctx, only={p.name for p in files})
    except BaseException as exc:
        for name in set(os.listdir(import_dir)) - before:
            with contextlib.suppress(OSError):
                _remove_entry(import_dir / name, import_dir)
        if isinstance(exc, OSError) and storage.is_out_of_space(exc):
            raise storage.DiskSpaceError(
                f"not enough disk space while copying the input: {exc}"
            ) from exc
        raise
    log.info("imported %d new file(s) with %r", len(created), import_name)
    return list(created)


class CleanAborted(JobError):
    """`clean` was not confirmed; nothing was deleted."""


def needs_confirmation(job: Job, config: PipelineConfig | None, registry: Registry) -> list[str]:
    """Reasons why cleaning should be confirmed by the user (empty list: safe).

    Without a usable `config` the number of waiting photos is unknown and only the
    regular-files check is done.
    """
    from nightlab.engine import run  # local import: engine depends on this module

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


@contextmanager
def job_lock(job: Job) -> Iterator[None]:
    """Exclusive, non-blocking lock on `.nightlab/run.lock` (released on exit or crash)."""
    with open(job.root / "run.lock", "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise JobError("job is locked by another process (a run or clean is active)") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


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

    folders = [_check_step_folder(job, name, "clean") for name in STEP_FOLDERS.values()]

    removed = 0
    for folder in folders:
        for entry in sorted(folder.iterdir()):
            _remove_entry(entry, folder)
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


def _remove_entry(entry: Path, folder: Path) -> None:
    """Remove one entry of a step folder without ever following symlinks."""
    if Path(os.path.realpath(entry.parent)) != Path(os.path.realpath(folder)):
        raise JobError(f"refusing to delete {entry}: not directly inside {folder}")
    if entry.is_symlink() or not entry.is_dir():
        entry.unlink()
    else:
        shutil.rmtree(entry)

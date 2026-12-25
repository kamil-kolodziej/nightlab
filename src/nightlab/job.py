"""Job layout: creation, opening, import of new input files and the lock."""

import contextlib
import fcntl
import logging
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nightlab import storage
from nightlab.config import PipelineConfig
from nightlab.input_record import InputRecord, InputRecordError, load_record, save_record
from nightlab.photos import scan_folder, supported_files
from nightlab.registry import Registry
from nightlab.steps import STEP_FOLDERS
from nightlab.tools.base import ImportInputError, ToolContext

log = logging.getLogger(__name__)

NIGHTLAB_DIR = ".nightlab"
VLM_CACHE_DIR = "vlm-cache"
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
            check_step_folder(job, name, "open the job")
    return job


def check_step_folder(job: Job, name: str, action: str) -> Path:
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
            except ImportInputError as exc:
                raise JobError(str(exc)) from exc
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


def check_import_names(
    tool: Any, import_name: str | None, files: list[Path], config: PipelineConfig
) -> None:
    """Refuse `files` whose names would clash in the import folder, as the real import does
    (raises JobError). For a dry run, which does not import; a tool without the check is
    skipped."""
    target_names = getattr(tool, "target_names", None)
    if target_names is not None and import_name is not None:
        try:
            target_names(files, config.options.get(import_name, {}).get("rename", "none"))
        except ImportInputError as exc:
            raise JobError(str(exc)) from exc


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
    if dry_run and fresh:
        check_import_names(tool, import_name, fresh, config)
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
                remove_entry(import_dir / name, import_dir)
        if isinstance(exc, OSError) and storage.is_out_of_space(exc):
            raise storage.DiskSpaceError(
                f"not enough disk space while copying the input: {exc}"
            ) from exc
        if isinstance(exc, ImportInputError):
            raise JobError(str(exc)) from exc
        raise
    log.info("imported %d new file(s) with %r", len(created), import_name)
    return list(created)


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


def remove_entry(entry: Path, folder: Path) -> None:
    """Remove one entry of a step folder without ever following symlinks."""
    if Path(os.path.realpath(entry.parent)) != Path(os.path.realpath(folder)):
        raise JobError(f"refusing to delete {entry}: not directly inside {folder}")
    if entry.is_symlink() or not entry.is_dir():
        entry.unlink()
    else:
        shutil.rmtree(entry)

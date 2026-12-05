"""Reconciliation engine: processes photos through the workflow steps."""

import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from nightlab.config import PipelineConfig, StepSpec
from nightlab.job import Job
from nightlab.kinds import KIND_PRIORITY, kind_of
from nightlab.photos import Photo, scan_folder
from nightlab.registry import Registry
from nightlab.report import PhotoProblem, RunReport, StepStats
from nightlab.steps import (
    PROCESSING_STEPS,
    README_NAME,
    SELECTION_STEPS,
    STEP_FOLDERS,
    STEPS,
    previous_step,
)
from nightlab.tools.base import PhotoError, ToolContext, is_import_tool, umask_mode

log = logging.getLogger(__name__)

FOLDER_STEPS = STEPS[:-1]  # steps that own a folder inside .nightlab/


def run(
    job: Job,
    config: PipelineConfig,
    registry: Registry,
    dry_run: bool = False,
    initial_positions: dict[str, int] | None = None,
) -> RunReport:
    """Reconcile steps 2-9 of a job. With `dry_run` nothing is written to disk.

    `initial_positions` (dry-run of a not yet created job) seeds virtual photos
    that sit in the import folder.
    """
    engine = _Engine(job, config, registry, dry_run, initial_positions or {})
    collector = _WarningCollector(engine.report)
    logger = logging.getLogger("nightlab")
    logger.addHandler(collector)
    try:
        report = engine.execute()
    except (KeyboardInterrupt, SystemExit):
        # never leave a stale report that looks current: write a partial one, marked
        engine.report.interrupted = True
        if not dry_run:
            engine.report.write_json(job.report_path)
        raise
    finally:
        logger.removeHandler(collector)
    if not dry_run:
        report.write_json(job.report_path)
    return report


class _WarningCollector(logging.Handler):
    """Collects WARNING records of the run into `report.warnings`."""

    def __init__(self, report: RunReport) -> None:
        super().__init__(level=logging.WARNING)
        self.report = report

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno == logging.WARNING:
            self.report.warnings.append(record.getMessage())


@dataclass
class _Engine:
    job: Job
    config: PipelineConfig
    registry: Registry
    dry_run: bool
    virtual_positions: dict[str, int]
    report: RunReport = field(default_factory=RunReport)
    virtual_done: set[str] = field(default_factory=set)
    virtual_in_folder: dict[str, set[str]] = field(default_factory=dict)
    scans: dict[str, dict[str, Photo]] = field(default_factory=dict)

    # ------------------------------------------------------------------ driver
    def execute(self) -> RunReport:
        self.report.dry_run = self.dry_run
        self.virtual_in_folder["import"] = set(self.virtual_positions)
        self._rescan()
        import_stats = StepStats(
            "import", self._label(self.config.steps["import"]), done=0, new=None, waiting=None
        )
        self.report.steps.append(import_stats)
        for step in PROCESSING_STEPS:
            self._process_step(step)
        self._rescan()
        for stats in self.report.steps:
            stats.done = self._count_in_folder(stats.step)
        return self.report

    def _rescan(self) -> None:
        self.scans = {step: scan_folder(self.job.step_dir(step)) for step in FOLDER_STEPS}
        self.scans["deliver"] = scan_folder(self.job.output)

    def _count_in_folder(self, step: str) -> int:
        """Photos that have a file in the step's folder (virtually, in a dry run)."""
        stems = set(self.scans[step])
        if self.dry_run:
            stems |= self.virtual_in_folder.get(step, set())
            if step == "deliver":
                stems |= self.virtual_done
        return len(stems)

    def _label(self, spec: StepSpec) -> str:
        return ",".join(spec.tools) if spec.kind == "tools" else spec.kind

    # --------------------------------------------------------------- positions
    def _positions(self) -> dict[str, int]:
        """Highest step-folder index (1-8) per photo that is not done."""
        done = set(self.scans["deliver"]) | self.virtual_done
        positions: dict[str, int] = {}
        for index, step in enumerate(FOLDER_STEPS, start=1):
            for stem in self.scans[step]:
                positions[stem] = max(positions.get(stem, 0), index)
        for stem, index in self.virtual_positions.items():
            positions[stem] = max(positions.get(stem, 0), index)
        return {stem: pos for stem, pos in positions.items() if stem not in done}

    # ------------------------------------------------------------------- steps
    def _process_step(self, step: str) -> None:
        self._rescan()
        index = STEPS.index(step) + 1
        spec = self.config.steps[step]
        stats = StepStats(step, self._label(spec), done=0, new=0, waiting=0)
        self.report.steps.append(stats)
        positions = self._positions()
        candidates = sorted(stem for stem, pos in positions.items() if pos == index - 1)
        log.debug("step %s (%s): %d candidate(s)", step, stats.tool, len(candidates))

        if spec.kind == "manual":
            self._process_gate(step, spec, stats, candidates, positions)
            return
        if step == "deliver" and spec.kind != "tools":
            raise PhotoError("deliver must be a tool")  # prevented by config validation

        folder = None if step == "deliver" else self.job.step_dir(step)
        for stem in candidates:
            try:
                made = self._process_photo(step, spec, stem, folder)
            except Exception as exc:
                self._fail(stats, step, stem, exc)
                continue
            if made:
                stats.new = (stats.new or 0) + 1
                self._advance(step, stem, index)

    def _advance(self, step: str, stem: str, index: int) -> None:
        if not self.dry_run:
            return
        if step == "deliver":
            self.virtual_done.add(stem)
        else:
            self.virtual_positions[stem] = index
            self.virtual_in_folder.setdefault(step, set()).add(stem)

    def _fail(self, stats: StepStats, step: str, stem: str, exc: Exception) -> None:
        message = str(exc) or exc.__class__.__name__
        log.error("step %s, photo %s: %s", step, stem, message)
        log.debug("traceback for %s/%s", step, stem, exc_info=exc)
        stats.errors += 1
        self.report.problems.append(PhotoProblem(step, stem, message))

    # -------------------------------------------------------------- manual gate
    def _process_gate(
        self,
        step: str,
        spec: StepSpec,
        stats: StepStats,
        candidates: list[str],
        positions: dict[str, int],
    ) -> None:
        prev = previous_step(step)
        waiting = []
        for stem in candidates:
            photo = self.scans[prev].get(stem)
            if photo is not None and photo.ambiguous:
                self._fail(
                    stats,
                    step,
                    stem,
                    PhotoError(f"ambiguous files in {STEP_FOLDERS[prev]} (several of one kind)"),
                )
            else:
                waiting.append(stem)
        stats.waiting = len(waiting)
        if step not in SELECTION_STEPS:
            self._check_placed_kinds(step, prev, positions)
            for stem in waiting:
                try:
                    self._materialise(prev, stem)
                except Exception as exc:
                    self._fail(stats, step, stem, exc)
        if not self.dry_run:
            try:
                self._write_readme(step, len(waiting))
            except OSError as exc:
                log.error("step %s: cannot write %s: %s", step, README_NAME, exc)
                stats.errors += 1
                self.report.problems.append(
                    PhotoProblem(step, "-", f"cannot write {README_NAME}: {exc}")
                )

    def _check_placed_kinds(self, step: str, prev: str, positions: dict[str, int]) -> None:
        index = STEPS.index(step) + 1
        for stem, photo in self.scans[step].items():
            if positions.get(stem) != index or photo.ambiguous:
                continue
            before = self.scans[prev].get(stem)
            if before is not None and not before.ambiguous and before.kind != photo.kind:
                log.warning(
                    "%s: file placed in %s is %s but %s was expected; using the placed file",
                    stem,
                    STEP_FOLDERS[step],
                    photo.kind,
                    before.kind,
                )

    def _materialise(self, step: str, stem: str) -> None:
        """Replace a symlinked working file in the step folder by a real copy."""
        photo = self.scans[step].get(stem)
        if photo is None or photo.ambiguous:
            return
        working = photo.working_file
        if step in SELECTION_STEPS and self.config.steps[step].kind == "manual":
            working = self._gate_working_file(stem)  # may live in 01_import: never copy that
            if working.parent != self.job.step_dir(step):
                return
        if not working.is_symlink() or self.dry_run:
            return
        if not working.exists():
            raise PhotoError(f"broken symlink {working.name}")
        _replace_with_copy(working)
        log.info("%s: materialised %s for editing", stem, working.name)

    def _write_readme(self, step: str, waiting: int) -> None:
        folder = self.job.step_dir(step)
        if step in SELECTION_STEPS:
            how = (
                "Selection gate: put a copy, a moved file or a symlink of every photo you want\n"
                "to keep into this folder (any file of the photo is enough, e.g. just the JPEG\n"
                "of a RAW+JPEG pair; the RAW is then developed). Photos not placed here wait."
            )
        else:
            how = (
                "Manual gate: edit the photo in an external program (or convert it) and save the\n"
                "result into this folder with the same file name stem. The waiting files in\n"
                f"{STEP_FOLDERS[previous_step(step)]} are real copies, safe to edit. "
                "Photos not placed here wait."
            )
        text = (
            f"nightlab manual step '{step}'\n\n"
            f"Photos waiting: {waiting}\n\n{how}\n\n"
            "Run `nightlab run` again afterwards. This file is ignored by nightlab.\n"
        )
        (folder / README_NAME).write_text(text, encoding="utf-8")

    # ----------------------------------------------------------- photo workers
    def _process_photo(self, step: str, spec: StepSpec, stem: str, folder: Path | None) -> bool:
        """Process one candidate. Returns True if the photo advanced."""
        if self.dry_run:
            if stem in self.scans[previous_step(step)]:  # real file: surface real problems
                self._input_file(step, stem)
            return True
        working = self._input_file(step, stem)
        if step == "deliver":
            return self._deliver(spec, stem, working)
        assert folder is not None
        if spec.kind == "none":
            _symlink_to_real(working, folder / working.name)
            return True
        self._run_tools(step, spec, stem, working, folder)
        return True

    def _input_file(self, step: str, stem: str) -> Path:
        """The working file feeding `step` for photo `stem`; raises PhotoError if unusable."""
        prev = previous_step(step)
        photo = self.scans[prev].get(stem)
        if photo is None:
            raise PhotoError("photo vanished from " + STEP_FOLDERS[prev])
        if photo.ambiguous:
            raise PhotoError(f"ambiguous files in {STEP_FOLDERS[prev]} (several files of one kind)")
        if prev in SELECTION_STEPS and self.config.steps[prev].kind == "manual":
            return self._gate_working_file(stem)
        if photo.broken:
            raise PhotoError(f"broken symlink in {STEP_FOLDERS[prev]}: {photo.working_file.name}")
        return photo.working_file

    def _gate_working_file(self, stem: str) -> Path:
        """Selection gate rule: choose the working file from the photo's source files."""
        chosen: dict[str, Path] = {}
        imported = self.scans["import"].get(stem)
        if imported is not None:
            if imported.ambiguous:
                raise PhotoError("ambiguous files in 01_import (several files of one kind)")
            chosen.update({k: v for k, v in imported.files.items() if k in ("raw", "jpeg")})
        placed = self.scans["cull"].get(stem)
        if placed is not None:
            if placed.ambiguous:
                raise PhotoError("ambiguous files in 02_cull (several files of one kind)")
            chosen.update(placed.files)
        for kind in KIND_PRIORITY:
            if kind in chosen:
                path = chosen[kind]
                if path.is_symlink() and not path.exists():
                    raise PhotoError(f"broken symlink: {path.name}")
                return path
        raise PhotoError("no usable file")

    def _source_files(self, stem: str) -> list[Path]:
        """raw/jpeg files of the photo in 01_import and 02_cull, symlinks resolved."""
        sources: list[Path] = []
        for step in ("import", "cull"):
            photo = self.scans[step].get(stem)
            if photo is None:
                continue
            for kind in ("raw", "jpeg"):
                path = photo.files.get(kind)
                if path is not None and path.exists():
                    sources.append(path.resolve())
        return sources

    def _context(self, tool_name: str, stem: str, kind: str) -> ToolContext:
        return ToolContext(
            photo_id=stem,
            options=dict(self.config.options.get(tool_name, {})),
            input_kind=kind,
            source_files=self._source_files(stem),
            logger=logging.getLogger(f"nightlab.tool.{tool_name}"),
        )

    def _chain(self, step: str, spec: StepSpec, stem: str, working: Path, tmp: Path) -> Path:
        """Run the step's tools in order inside `tmp`; return the final file (maybe `working`)."""
        current = working
        kind = kind_of(working) or ""
        for position, name in enumerate(spec.tools):
            tool = self.registry.get(step, name)
            if is_import_tool(tool):
                continue
            if kind not in tool.accepts:
                log.warning(
                    "%s: tool %r (step %s) does not accept %s files; skipping it",
                    stem,
                    name,
                    step,
                    kind,
                )
                continue
            out_dir = tmp / f"t{position}"
            out_dir.mkdir()
            result = tool.run(current, out_dir, self._context(name, stem, kind))
            if not result.is_file() or result.resolve().parent != out_dir.resolve():
                raise PhotoError(
                    f"tool {name!r} must return a regular file inside its out_dir (got {result})"
                )
            current = result
            kind = kind_of(result) or ""
            if not kind:
                raise PhotoError(f"tool {name!r} produced unsupported file {result.name!r}")
        return current

    def _run_tools(self, step: str, spec: StepSpec, stem: str, working: Path, folder: Path) -> None:
        with tempfile.TemporaryDirectory(dir=folder, prefix=".tmp-") as tmp_name:
            final = self._chain(step, spec, stem, working, Path(tmp_name))
            if final == working:  # no tool applied: pass through like `none`
                _symlink_to_real(working, folder / working.name)
                return
            os.replace(final, folder / f"{stem}{final.suffix}")

    def _deliver(self, spec: StepSpec, stem: str, working: Path) -> bool:
        output = self.job.output
        with tempfile.TemporaryDirectory(dir=self.job.root, prefix=".tmp-deliver-") as tmp_name:
            tmp = Path(tmp_name)
            final = self._chain("deliver", spec, stem, working, tmp)
            if final == working:
                final = tmp / working.name
                shutil.copyfile(working, final)
            target = output / f"{stem}{final.suffix}"
            if not _link_no_overwrite(final, target):
                log.warning(
                    "%s: %s already exists in the output; not overwritten", stem, target.name
                )
                return False
        return True


# ------------------------------------------------------------------ file helpers
def _symlink_to_real(working: Path, dest: Path) -> None:
    os.symlink(os.path.realpath(working), dest)


def _replace_with_copy(link: Path) -> None:
    """Atomically replace a symlink by a real copy of its target."""
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-materialise-", dir=link.parent)
    os.close(fd)
    try:
        shutil.copyfile(link, tmp_name)
        shutil.copystat(link, tmp_name)
        os.replace(tmp_name, link)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _link_no_overwrite(source: Path, target: Path) -> bool:
    """Atomically publish a copy of `source` as `target` without ever overwriting.

    The content is first written completely (and fsynced) to a hidden temp file in the
    target folder, so a crash can never leave a truncated `target`. Then the final name
    is claimed with `os.link`, which fails if it exists. If hard links are unsupported,
    an existence check followed by `os.rename` is used (tiny race window: a file created
    by another process between check and rename would be replaced).
    Returns False if `target` already exists.
    """
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-deliver-", dir=target.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst, open(source, "rb") as src:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fchmod(dst.fileno(), umask_mode())  # mkstemp creates 0600
            os.fsync(dst.fileno())
        try:
            os.link(tmp, target)
            return True
        except FileExistsError:
            return False
        except OSError:
            pass  # hard links unsupported on this filesystem
        if os.path.lexists(target):
            return False
        os.rename(tmp, target)
        return True
    finally:
        tmp.unlink(missing_ok=True)

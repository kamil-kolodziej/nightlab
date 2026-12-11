"""Reconciliation engine: processes photos through the workflow steps."""

import logging
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from nightlab import storage
from nightlab.batch import BatchRunner, plan_tools
from nightlab.config import PipelineConfig, StepSpec
from nightlab.fileops import link_no_overwrite, replace_with_copy, symlink_to_real
from nightlab.job import PUBLISHED_FILE, Job
from nightlab.kinds import KIND_PRIORITY, kind_of
from nightlab.photos import Photo, scan_folder
from nightlab.progress import NullProgress, ProgressReporter
from nightlab.published import PublishedLog
from nightlab.registry import Registry
from nightlab.rejection import (
    REJECTED_DIR,
    publish_rejected,
    read_rejected_section,
    unknown_rejection,
)
from nightlab.report import (
    HintEntry,
    PhotoProblem,
    RejectedEntry,
    RunReport,
    StepStats,
    read_last_run,
)
from nightlab.requirements import used_tools
from nightlab.selection import KEEP, OWNER, REASON, REJECT, SELECTION_FILE, Selection
from nightlab.steps import (
    PROCESSING_STEPS,
    README_NAME,
    SELECTION_STEPS,
    STEP_FOLDERS,
    STEPS,
    previous_step,
)
from nightlab.storage import DiskSpaceError, is_out_of_space
from nightlab.tools.base import PhotoError
from nightlab.tools.imageio import use_tiff_compression
from nightlab.vlm import VlmError, VlmReport, VlmRuntime, VlmStartError, use_runtime

log = logging.getLogger(__name__)

FOLDER_STEPS = STEPS[:-1]  # steps that own a folder inside .nightlab/
#: The step where the owner decides which photos stay.
SELECTION_STEP = "cull"
#: The (1-based) index of that step.
SELECTION_INDEX = STEPS.index(SELECTION_STEP) + 1


def run(
    job: Job,
    config: PipelineConfig,
    registry: Registry,
    dry_run: bool = False,
    initial_positions: dict[str, int] | None = None,
    progress: ProgressReporter | None = None,
) -> RunReport:
    """Reconcile steps 2-9 of a job. With `dry_run` nothing is written to disk.

    `initial_positions` (dry-run of a not yet created job) seeds virtual photos
    that sit in the import folder. `progress` is told how far the run has come.
    """
    engine = _Engine(
        job, config, registry, dry_run, initial_positions or {}, progress or NullProgress()
    )
    collector = _WarningCollector(engine.report)
    logger = logging.getLogger("nightlab")
    logger.addHandler(collector)
    try:
        with (
            use_tiff_compression(config.storage.tiff_compression),
            _vlm_session(engine, job, config, registry),
        ):
            report = engine.execute()
    except (KeyboardInterrupt, SystemExit, VlmError, DiskSpaceError) as exc:
        # never leave a stale report that looks current: write a partial one, marked
        engine.report.interrupted = True
        if isinstance(exc, DiskSpaceError):
            engine.report.stopped = str(exc)
        engine.sync_rejected(best_effort=True)
        if not dry_run:
            try:
                engine.report.write_json(job.report_path)
            except OSError as write_error:  # never let this hide why the run stopped
                log.warning("could not write the partial report: %s", write_error)
        raise
    finally:
        logger.removeHandler(collector)
        engine.owned.save()  # whatever was recorded before a stop
    if not dry_run:
        report.write_json(job.report_path)
    return report


@contextmanager
def _vlm_session(
    engine: "_Engine", job: Job, config: PipelineConfig, registry: Registry
) -> Iterator[None]:
    """Open the model session if a configured tool uses the model; the server is started on
    the first question and stopped when the run ends, however it ends."""
    if engine.dry_run or not any(
        getattr(tool, "uses_vlm", False) for tool in used_tools(config, registry)
    ):
        yield
        return
    engine.report.vlm = VlmReport()
    runtime = VlmRuntime(
        config.vlm_settings(),
        cache_dir=job.vlm_cache_path,
        report=engine.report.vlm,
        state_dir=job.root,
    )
    with use_runtime(runtime):
        yield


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
    progress: ProgressReporter = field(default_factory=NullProgress)
    report: RunReport = field(default_factory=RunReport)
    virtual_done: set[str] = field(default_factory=set)
    virtual_in_folder: dict[str, set[str]] = field(default_factory=dict)
    scans: dict[str, dict[str, Photo]] = field(default_factory=dict)
    rejected_scans: dict[str, dict[str, Photo]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.owned = PublishedLog(self.job.root / PUBLISHED_FILE)
        self.runner = BatchRunner(
            config=self.config,
            registry=self.registry,
            report=self.report,
            source_files=self._source_files,
            input_file=self._input_file,
            fail=self._fail,
            advance=self._advance,
            guard_space=self._guard_space,
            superseded=self._superseded,
            published=self._published,
            progress=self.progress,
        )

    # ------------------------------------------------------------------ driver
    def execute(self) -> RunReport:
        self.report.dry_run = self.dry_run
        if not self.dry_run:
            self._carry_over()
        self.progress.set_steps(PROCESSING_STEPS)
        self.virtual_in_folder["import"] = set(self.virtual_positions)
        self._rescan()
        if not self.dry_run:
            self._apply_owner_decisions()
        import_stats = StepStats(
            "import",
            self._label(self.config.steps["import"]),
            done=0,
            new=None,
            rejected=None,
            waiting=None,
        )
        self.report.steps.append(import_stats)
        for step in PROCESSING_STEPS:
            self._process_step(step)
        self._rescan()
        for stats in self.report.steps:
            stats.done = self._count_in_folder(stats.step)
        self.sync_rejected()
        return self.report

    def _carry_over(self) -> None:
        """Take over the data of the previous run.

        A run that is resumed (or that only processes some photos again) must not lose what
        the earlier runs applied, measured and hinted (#11).
        """
        try:
            previous = read_last_run(self.job.report_path)
        except Exception as exc:  # incl. RecursionError and OverflowError of a hostile report
            log.warning(
                "the previous report.json could not be read (%s); "
                "the data of the earlier runs is lost",
                exc,
            )
            return
        self.report.carry_over(previous)

    def sync_rejected(self, best_effort: bool = False) -> None:
        """Set `report.rejected` to the photos that are rejected according to the folders.

        Entries of earlier runs are kept while the photo is still rejected; photos without
        an entry (new this run, or the report was lost) get one. With `best_effort`
        (interruption) failures are logged and ignored.
        """
        try:
            self._rescan()
            rejected_at = self._rejected_at(self._positions())
            previous = self._previous_rejected()
            current: dict[str, RejectedEntry] = {}
            new = {entry.photo: entry for entry in self.report.new_rejections}
            for stem, index in sorted(rejected_at.items()):
                step = FOLDER_STEPS[index - 1]
                entry = new.get(stem) or previous.get(stem)
                if entry is None or entry.step != step:
                    entry = self._unknown_rejection(stem, step)
                current[stem] = entry
            self.report.rejected = current
        except Exception as exc:
            if not best_effort:
                raise
            log.debug("could not determine the rejected photos: %s", exc)
            self.report.rejected = self._carried_over_rejected()

    def _carried_over_rejected(self) -> dict[str, RejectedEntry]:
        """Fallback when the folders cannot be examined (interruption): the previous report's
        entries plus the rejections of this run."""
        try:
            carried = read_rejected_section(self.job.report_path)
        except Exception:  # a hostile or damaged report must never break the run
            carried = {}
        carried.update({entry.photo: entry for entry in self.report.new_rejections})
        return carried

    def _previous_rejected(self) -> dict[str, RejectedEntry]:
        """The `rejected` section of the previous report ({} if there is none)."""
        try:
            return read_rejected_section(self.job.report_path)
        except Exception as exc:  # incl. RecursionError and OverflowError of a hostile report
            # a dry run (also the one `clean` does) stays quiet: nothing is rewritten by it
            level = logging.DEBUG if self.dry_run else logging.WARNING
            log.log(
                level,
                "the previous report.json could not be read (%s); "
                "the reasons of earlier rejections are unknown",
                exc,
            )
            return {}

    def _unknown_rejection(self, stem: str, step: str) -> RejectedEntry:
        photo = self.rejected_scans[step][stem]
        return unknown_rejection(stem, step, photo.working_file)

    def _rescan(self) -> None:
        self.scans = {step: scan_folder(self.job.step_dir(step)) for step in FOLDER_STEPS}
        self.scans["deliver"] = scan_folder(self.job.output)
        self.rejected_scans = {
            step: scan_folder(self.job.step_dir(step) / REJECTED_DIR) for step in FOLDER_STEPS[1:]
        }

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

    def _rejected_at(self, positions: dict[str, int]) -> dict[str, int]:
        """Photos that are rejected, with the (1-based) index of the step that rejected them.

        A photo is rejected at step k if any of its files is in `0k_<step>/_rejected/` and
        none is in folder k or later (its position is below k). Restoring a photo means
        putting a file into folder k, which raises its position.
        """
        done = set(self.scans["deliver"]) | self.virtual_done
        result: dict[str, int] = {}
        for index, step in enumerate(FOLDER_STEPS, start=1):
            if step == "import":
                continue
            for stem in self.rejected_scans[step]:
                if stem not in done and positions.get(stem, 0) < index:
                    result[stem] = index  # later steps overwrite earlier ones
        return result

    # ------------------------------------------------------- the decisions of the owner
    def _apply_owner_decisions(self) -> None:
        """The decisions the owner made in the review page (`nightlab review`).

        A photo the owner keeps goes on through the workflow, even when a judge has rejected
        it (the rejection is taken back and the photo is put into the folder of the step, so
        that it is not judged again). A photo the owner rejects is published in the
        `_rejected/` folder of the step after the one it is in, so that the workflow stops
        with it.
        """
        selection = Selection.load(self.job.root / SELECTION_FILE)
        if not selection.decisions:
            return
        done = set(self.scans["deliver"])
        for stem, choice in sorted(selection.decisions.items()):
            if stem in done:
                continue
            try:
                if choice == KEEP:
                    self._keep_by_owner(stem)
                elif choice == REJECT:
                    self._reject_by_owner(stem)
            except Exception as exc:
                log.warning("%s: the decision of the owner cannot be applied (%s)", stem, exc)
                self.report.problems.append(
                    PhotoProblem("review", stem, f"the decision of the owner: {exc}")
                )

    def _rejected_steps(self, stem: str) -> list[str]:
        """The steps whose `_rejected/` folder holds the photo (empty when it is not rejected)."""
        return [step for step in FOLDER_STEPS[1:] if stem in self.rejected_scans[step]]

    def _rejected_step(self, stem: str) -> str | None:
        """The step whose `_rejected/` folder holds the photo (None when it is not rejected)."""
        steps = self._rejected_steps(stem)
        return steps[0] if steps else None

    def _keep_by_owner(self, stem: str) -> None:
        """The owner keeps the photo: the rejection is taken back and the photo goes on."""
        for step in self._rejected_steps(stem):
            for path in self.rejected_scans[step][stem].files.values():
                path.unlink(missing_ok=True)
            self.report.hints.append(
                HintEntry(photo=stem, step=step, tool=OWNER, text="the owner kept this photo")
            )
            log.info("%s: kept by the owner", stem)
        # a photo that is still waiting for the selection is put into the folder of the
        # selection step: the judges of that step do not see it again and it goes on
        if self._positions().get(stem, 1) < SELECTION_INDEX:
            self._restore_into(SELECTION_STEP, stem)

    def _restore_into(self, step: str, stem: str) -> None:
        """Put a link to the source file of the photo into the folder of the step."""
        imported = self.scans["import"].get(stem)
        if imported is None:
            raise PhotoError("the photo is not in 01_import any more")
        source = imported.working_file
        target = self.job.step_dir(step) / source.name
        if os.path.lexists(target):
            return
        symlink_to_real(source, target)
        log.info("%s: restored into %s", stem, STEP_FOLDERS[step])

    def _reject_by_owner(self, stem: str) -> None:
        """The owner rejects the photo: it is published in the `_rejected/` folder."""
        if self._rejected_step(stem) is not None:
            return  # it is rejected already
        positions = self._positions()
        position = positions.get(stem, 1)
        index = position + 1
        if index > len(FOLDER_STEPS):
            log.warning(
                "%s: the photo has already been exported; it cannot be rejected any more",
                stem,
            )
            return
        step = FOLDER_STEPS[index - 1]
        imported = self.scans["import"].get(stem)
        if imported is None:
            raise PhotoError("the photo is not in 01_import any more")
        files = [imported.working_file]
        if kind_of(imported.working_file) == "raw":
            jpegs = [p for p in imported.files.values() if kind_of(p) == "jpeg"]
            files.extend(jpegs[:1])
        publish_rejected(self.job.step_dir(step), stem, files)
        self.report.new_rejections.append(
            RejectedEntry(
                photo=stem,
                step=step,
                tool=OWNER,
                reason=REASON,
                scores=dict(self.report.merged_scores().get(stem, {})),
                since=datetime.now().astimezone().isoformat(timespec="seconds"),
            )
        )
        log.info("%s: rejected by the owner", stem)

    # ------------------------------------------------------------------- steps
    def _process_step(self, step: str) -> None:
        self._rescan()
        index = STEPS.index(step) + 1
        spec = self.config.steps[step]
        stats = StepStats(step, self._label(spec), done=0, new=0, waiting=0)
        self.report.steps.append(stats)
        positions = self._positions()
        rejected_at = self._rejected_at(positions)
        # a photo that is rejected anywhere is a candidate nowhere
        candidates = sorted(
            stem for stem, pos in positions.items() if pos == index - 1 and stem not in rejected_at
        )
        log.debug("step %s (%s): %d candidate(s)", step, stats.tool, len(candidates))
        self.progress.step_started(step, len(candidates))

        if spec.kind == "manual":
            self._process_gate(step, spec, stats, candidates, positions)
            return
        if spec.kind == "tools" and candidates and not self.dry_run:
            self._guard_space(None)
        if step == "deliver" and spec.kind != "tools":
            raise PhotoError("deliver must be a tool")  # prevented by config validation

        folder = None if step == "deliver" else self.job.step_dir(step)
        if spec.kind == "tools" and step != "deliver":
            assert folder is not None
            if not self.dry_run:
                self.runner.process(step, spec, candidates, folder, stats, index)
                return
            if any(t.judge for t in plan_tools(self.registry, step, spec.tools)):
                stats.rejected = None  # judges are not executed in a dry run
        total = len(candidates)
        done = 0
        for stem in candidates:
            try:
                made = self._process_photo(step, spec, stem, folder)
            except Exception as exc:
                self._fail(stats, step, stem, exc)
                self.progress.photo_done(step, done + 1, total)
                done += 1
                continue
            if made:
                stats.new = (stats.new or 0) + 1
                self._advance(step, stem, index)
            self.progress.photo_done(step, done + 1, total)
            done += 1

    def _advance(self, step: str, stem: str, index: int) -> None:
        if not self.dry_run:
            return
        if step == "deliver":
            self.virtual_done.add(stem)
        else:
            self.virtual_positions[stem] = index
            self.virtual_in_folder.setdefault(step, set()).add(stem)

    def _fail(self, stats: StepStats, step: str, stem: str, exc: Exception) -> None:
        if isinstance(exc, VlmStartError | DiskSpaceError):
            raise exc  # the model cannot be used at all, or the disk is full: the whole run
        if is_out_of_space(exc):
            raise DiskSpaceError(self._full_message(step, stem)) from exc
        message = str(exc) or exc.__class__.__name__
        log.error("step %s, photo %s: %s", step, stem, message)
        log.debug("traceback for %s/%s", step, stem, exc_info=exc)
        stats.errors += 1
        self.report.problems.append(PhotoProblem(step, stem, message))

    # ------------------------------------------------------------------- storage
    def _guard_space(self, source: Path | None, output: bool = False) -> None:
        """Stop the run if the disk has too little room for the next write (the estimate is
        based on the file the write is made from). With `output` the output folder is checked
        as well when it is on another filesystem than the job's folders."""
        need = storage.estimate_write_bytes(source) if source is not None else 0
        minimum = self.config.storage.min_free_gb
        storage.check_free_space(self.job.root, minimum, need)
        if output and not storage.same_filesystem(self.job.root, self.job.output):
            storage.check_free_space(self.job.output, minimum, need)

    def _full_message(self, step: str, stem: str) -> str:
        try:
            free = f"{storage.free_bytes(self.job.root) / storage.GIGABYTE:.1f} GB free"
        except OSError:
            free = "no space left"
        return f"not enough disk space: {free} while writing {stem} in step {step}"

    def _earlier_folders(self, step: str, kinds: tuple[str, ...]) -> list[Path]:
        """The folders before `step` of steps of one of `kinds` (never the import, a selection
        step or a manual step: their files may be the user's)."""
        return [
            self.job.step_dir(earlier)
            for earlier in STEPS[: STEPS.index(step)]
            if earlier != "import"
            and earlier not in SELECTION_STEPS
            and self.config.steps[earlier].kind in kinds
        ]

    def _published(self, target: Path) -> None:
        """Remember that nightlab wrote `target`, if it may be cleaned up later."""
        storage_settings = self.config.storage
        if not self.dry_run and (
            not storage_settings.keep_intermediates or storage_settings.clean_delivered
        ):
            self.owned.record(target)

    def _superseded(self, step: str, stem: str) -> None:
        """`step` has published a new file of `stem`: drop the older real files."""
        if not self.dry_run and not self.config.storage.keep_intermediates:
            self._drop_intermediates(step, stem)
        self.owned.save()  # once per photo and step

    def _drop_intermediates(self, step: str, stem: str) -> None:
        try:
            deleted: list[Path] = []
            count = storage.remove_intermediates(
                self._earlier_folders(step, ("tools",)), stem, self.job.root, self.owned, deleted
            )
            # links of pass-through and `none` steps to what was just deleted would leave the
            # photo with a dangling link as its latest file
            storage.remove_dangling_links(
                self._earlier_folders(step, ("tools", "none")), stem, self.job.root, deleted
            )
        except OSError as exc:  # a failed cleanup costs disk space, never the photo
            log.warning("%s: could not remove intermediate files: %s", stem, exc)
            return
        if count:
            log.debug("%s: removed %d intermediate file(s) before %s", stem, count, step)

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
        replace_with_copy(working)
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
        symlink_to_real(working, folder / working.name)  # `none`
        return True

    def _input_file(self, step: str, stem: str) -> Path:
        """The working file feeding `step` for photo `stem`; raises PhotoError if unusable."""
        prev = previous_step(step)
        photo = self.scans[prev].get(stem)
        if photo is None:
            raise PhotoError("photo vanished from " + STEP_FOLDERS[prev])
        if photo.ambiguous:
            raise PhotoError(f"ambiguous files in {STEP_FOLDERS[prev]} (several files of one kind)")
        if prev in SELECTION_STEPS and (
            self.config.steps[prev].kind == "manual"
            or self._links_to_source(photo.working_file, stem)
        ):
            # selected photos (linked by the engine or restored by the user) continue with
            # the best of their source files, so e.g. a restored preview JPEG selects the RAW;
            # a link to some other file (say, an externally edited JPEG) is used as it is
            return self._gate_working_file(stem)
        if photo.broken:
            raise PhotoError(f"broken symlink in {STEP_FOLDERS[prev]}: {photo.working_file.name}")
        return photo.working_file

    def _links_to_source(self, path: Path, stem: str) -> bool:
        """Is `path` a symlink to one of the photo's imported raw/jpeg files?"""
        if not path.is_symlink():
            return False
        imported = self.scans["import"].get(stem)
        if imported is None:
            return False
        target = os.path.realpath(path)
        return any(
            os.path.realpath(source) == target
            for kind, source in imported.files.items()
            if kind in ("raw", "jpeg")
        )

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

    def _deliver(self, spec: StepSpec, stem: str, working: Path) -> bool:
        output = self.job.output
        self._guard_space(working, output=True)
        with tempfile.TemporaryDirectory(dir=self.job.root, prefix=".tmp-deliver-") as tmp_name:
            tmp = Path(tmp_name)
            tools = plan_tools(self.registry, "deliver", spec.tools)
            final = self.runner.chain("deliver", tools, stem, working, tmp, {})
            if final == working:
                final = tmp / working.name
                shutil.copyfile(working, final)
            target = output / f"{stem}{final.suffix}"
            if not link_no_overwrite(final, target):
                log.warning(
                    "%s: %s already exists in the output; not overwritten", stem, target.name
                )
                return False
        if self.config.storage.clean_delivered:
            self._drop_intermediates("deliver", stem)
        self.owned.save()
        return True

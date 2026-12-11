"""Running the tools and judges of one step over its candidate photos.

A step value may mix processing tools and judges. Tools up to the last judge run position
by position across all candidates (a group judge needs the whole batch); the tools after
the last judge run photo by photo and each photo is published as soon as it is finished.
"""

import logging
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Any

from nightlab.config import PipelineConfig, StepSpec
from nightlab.fileops import snapshot, symlink_to_real
from nightlab.kinds import kind_of
from nightlab.progress import NullProgress, ProgressReporter
from nightlab.registry import Registry
from nightlab.rejection import publish_rejected
from nightlab.report import HintEntry, RejectedEntry, RunReport, StepStats
from nightlab.steps import SELECTION_STEPS
from nightlab.tools.base import (
    CorruptOutputError,
    JudgeInput,
    PhotoError,
    ToolContext,
    Verdict,
    is_import_tool,
    is_judge,
)

log = logging.getLogger(__name__)

#: How often a tool is run again when the file it wrote cannot be read back.
TOOL_ATTEMPTS = 2


@dataclass(frozen=True)
class PlannedTool:
    """A tool of a step's list: its position, name, instance and whether it is a judge."""

    position: int
    name: str
    tool: Any
    judge: bool


def plan_tools(registry: Registry, step: str, names: Sequence[str]) -> list[PlannedTool]:
    """The tools that act on photos (import tools are left out), in list order."""
    planned = []
    for position, name in enumerate(names):
        tool = registry.get(step, name)
        if not is_import_tool(tool):
            planned.append(PlannedTool(position, name, tool, is_judge(tool)))
    return planned


@dataclass
class _Item:
    """A photo travelling through the tools of one step."""

    stem: str
    working: Path  # the step's input file
    current: Path  # the file the next tool reads (the input, or a tool's output)
    scores: dict[str, float] = field(default_factory=dict)
    tmp: Path | None = None  # temporary directory for intermediate files


@dataclass
class BatchRunner:
    """Executes the tools of steps for the engine, which supplies the photo-level services."""

    config: PipelineConfig
    registry: Registry
    report: RunReport
    source_files: Callable[[str], list[Path]]
    input_file: Callable[[str, str], Path]  # (step, stem) -> the step's input working file
    fail: Callable[[StepStats, str, str, Exception], None]
    advance: Callable[[str, str, int], None]
    #: called with the file a tool is about to write from; raises when the disk is too full
    guard_space: Callable[[Path | None], None] = lambda source: None
    #: called with (step, stem) after a step published a new file of the photo
    superseded: Callable[[str, str], None] = lambda step, stem: None
    #: called with the file a step has just published into its folder
    published: Callable[[Path], None] = lambda target: None
    #: tells how far the run has come (the step, the photos that are done)
    progress: ProgressReporter = field(default_factory=NullProgress)
    #: The photos of the current step that have left it, and how many there are.
    _done: int = 0
    _total: int = 0

    # --------------------------------------------------------------- one step
    def process(
        self,
        step: str,
        spec: StepSpec,
        candidates: list[str],
        folder: Path,
        stats: StepStats,
        index: int,
    ) -> None:
        """Run the tools of `step` over `candidates` and publish the results in `folder`."""
        tools = plan_tools(self.registry, step, spec.tools)
        last_judge = max((t.position for t in tools if t.judge), default=-1)
        items: list[_Item] = []
        self._done = 0
        self._total = len(candidates)
        for stem in candidates:
            try:
                working = self.input_file(step, stem)
            except Exception as exc:
                self.fail(stats, step, stem, exc)
                self._photo_left(step)
                continue
            items.append(_Item(stem, working, working))
        with ExitStack() as stack:
            for planned in tools:
                if planned.position > last_judge:
                    break
                if planned.judge:
                    items = self._apply_judge(step, planned, items, folder, stats)
                else:
                    items = self._apply_processor(step, planned, items, folder, stats, stack)
            self.progress.judge_finished(step)
            trailing = [t for t in tools if t.position > last_judge]
            for item in items:
                try:
                    self._finish(step, trailing, item, folder, stack)
                except Exception as exc:
                    self.fail(stats, step, item.stem, exc)
                    self._photo_left(step)
                    continue
                finally:
                    self._drop(item)
                stats.new = (stats.new or 0) + 1
                self.advance(step, item.stem, index)
                self._photo_left(step)

    def _photo_left(self, step: str) -> None:
        """A photo of the step has left it (published, rejected or failed)."""
        self._done += 1
        self.progress.photo_done(step, self._done, self._total)

    # -------------------------------------------------------------- processors
    def chain(
        self,
        step: str,
        tools: Sequence[PlannedTool],
        stem: str,
        working: Path,
        tmp: Path,
        scores: dict[str, float],
    ) -> Path:
        """Run processing tools in order inside `tmp`; return the final file (maybe `working`)."""
        current = working
        for planned in tools:
            if planned.judge:
                continue
            out_dir = tmp / f"t{planned.position}"
            out_dir.mkdir()
            produced = self._run_processor(step, planned, stem, current, out_dir, scores)
            self._discard(current, produced, tmp)
            current = produced
        return current

    def _run_processor(
        self,
        step: str,
        planned: PlannedTool,
        stem: str,
        current: Path,
        out_dir: Path,
        scores: dict[str, float],
    ) -> Path:
        """Run one processing tool on `current`; returns its output (or `current` if skipped)."""
        kind = kind_of(current) or ""
        if kind not in planned.tool.accepts:
            log.warning(
                "%s: tool %r (step %s) does not accept %s files; skipping it",
                stem,
                planned.name,
                step,
                kind,
            )
            out_dir.rmdir()
            return current
        ctx = self._context(planned.name, stem, kind, step)
        self.guard_space(current)
        result: Path = self._run_tool(planned, stem, current, out_dir, ctx)
        if not result.is_file() or result.resolve().parent != out_dir.resolve():
            raise PhotoError(
                f"tool {planned.name!r} must return a regular file inside its out_dir "
                f"(got {result})"
            )
        if not kind_of(result):
            raise PhotoError(f"tool {planned.name!r} produced unsupported file {result.name!r}")
        self._collect(step, planned.name, stem, ctx, scores)
        return result

    def _run_tool(
        self, planned: PlannedTool, stem: str, current: Path, out_dir: Path, ctx: ToolContext
    ) -> Path:
        """Run the tool; a file it wrote that cannot be read back is run again (#10).

        A broken file is often a hiccup of the disk and not of the tool, so the tool
        gets a second try before the photo fails.
        """
        for attempt in range(1, TOOL_ATTEMPTS + 1):
            try:
                result: Path = self._guarded(
                    planned.name,
                    [current, *self.source_files(stem)],
                    lambda: planned.tool.run(current, out_dir, ctx),
                )
                return result
            except CorruptOutputError as exc:
                if attempt == TOOL_ATTEMPTS:
                    raise
                log.warning("%s: %s; running %s again", stem, exc, planned.name)
                _empty_dir(out_dir)
        raise PhotoError(f"tool {planned.name!r} could not be run")

    def _apply_processor(
        self,
        step: str,
        planned: PlannedTool,
        items: list[_Item],
        folder: Path,
        stats: StepStats,
        stack: ExitStack,
    ) -> list[_Item]:
        survivors = []
        for item in items:
            try:
                tmp = self._item_tmp(item, folder, stack)
                out_dir = tmp / f"t{planned.position}"
                out_dir.mkdir()
                produced = self._run_processor(
                    step, planned, item.stem, item.current, out_dir, item.scores
                )
                self._discard(item.current, produced, tmp)
                item.current = produced
            except Exception as exc:
                self.fail(stats, step, item.stem, exc)
                self._drop(item)
                continue
            survivors.append(item)
        return survivors

    def _finish(
        self,
        step: str,
        trailing: list[PlannedTool],
        item: _Item,
        folder: Path,
        stack: ExitStack,
    ) -> None:
        """Run the processing tools after the last judge and publish the photo."""
        final = item.current
        if trailing:
            tmp = self._item_tmp(item, folder, stack)
            final = self.chain(step, trailing, item.stem, item.current, tmp, item.scores)
        if final == item.working:  # no tool applied: pass through like `none`
            symlink_to_real(item.working, folder / item.working.name)
        else:
            target = folder / f"{item.stem}{final.suffix}"
            os.replace(final, target)
            self.published(target)
            self.superseded(step, item.stem)

    def _item_tmp(self, item: _Item, folder: Path, stack: ExitStack) -> Path:
        """The item's temporary directory (created on first use, removed at the latest when
        the step is done, earlier if the item is finished or dropped)."""
        if item.tmp is None:
            item.tmp = Path(tempfile.mkdtemp(dir=folder, prefix=".tmp-"))
            stack.callback(shutil.rmtree, item.tmp, ignore_errors=True)
        return item.tmp

    @staticmethod
    def _discard(previous: Path, produced: Path, tmp: Path) -> None:
        """The next tool has succeeded: the previous tool's output (a file in one of the item's
        temporary folders, never the step's input) is not needed any more."""
        if previous == produced or previous.is_symlink():
            return
        if os.path.realpath(previous.parent.parent) != os.path.realpath(tmp):
            return  # the step's own input or any file outside the item's temporary folders
        previous.unlink(missing_ok=True)

    @staticmethod
    def _drop(item: _Item) -> None:
        """Free the item's temporary files (it is rejected, failed or published)."""
        if item.tmp is not None:
            shutil.rmtree(item.tmp, ignore_errors=True)

    # ------------------------------------------------------------------ judges
    def _judge_input(self, item: _Item) -> JudgeInput:
        return JudgeInput(
            stem=item.stem,
            working_file=item.current,
            kind=kind_of(item.current) or "",
            source_files=tuple(self.source_files(item.stem)),
            scores=MappingProxyType(dict(item.scores)),
        )

    def _apply_judge(
        self,
        step: str,
        planned: PlannedTool,
        items: list[_Item],
        folder: Path,
        stats: StepStats,
    ) -> list[_Item]:
        """Evaluate the photos; rejected ones are published and leave the batch."""
        accepted = []
        for item in items:
            kind = kind_of(item.current) or ""
            if kind in planned.tool.accepts:
                accepted.append(item)
            else:
                log.warning(
                    "%s: judge %r (step %s) does not accept %s files; keeping the photo",
                    item.stem,
                    planned.name,
                    step,
                    kind,
                )
        verdicts, failed = self._ask_judge(step, planned, accepted, stats)
        survivors = []
        for item in items:
            if item.stem in failed:
                self._drop(item)
                self._photo_left(step)
                continue
            verdict = verdicts.get(item.stem)
            if verdict is None:  # not evaluated (kind not accepted)
                survivors.append(item)
                continue
            self._note_verdict(step, planned.name, item, verdict)
            if verdict.keep:
                survivors.append(item)
                continue
            try:
                self._reject(step, planned.name, item, verdict, folder)
            except Exception as exc:
                self.fail(stats, step, item.stem, exc)
                self._photo_left(step)
                continue
            finally:
                self._drop(item)
            stats.rejected = (stats.rejected or 0) + 1
            self._photo_left(step)
        return survivors

    def _ask_judge(
        self, step: str, planned: PlannedTool, items: list[_Item], stats: StepStats
    ) -> tuple[dict[str, Verdict], set[str]]:
        """Collect a verdict per photo; returns (verdicts, stems whose evaluation failed)."""
        if planned.tool.group:
            return self._ask_group_judge(step, planned, items, stats)
        verdicts: dict[str, Verdict] = {}
        failed: set[str] = set()
        for number, item in enumerate(items, start=1):
            try:
                ctx = self._context(planned.name, item.stem, kind_of(item.current) or "", step)
                verdict = self._guarded(
                    planned.name,
                    [item.current, *self.source_files(item.stem)],
                    partial(planned.tool.judge, self._judge_input(item), ctx),
                )
                if not isinstance(verdict, Verdict):
                    raise PhotoError(f"judge {planned.name!r} must return a Verdict")
            except Exception as exc:
                self.fail(stats, step, item.stem, exc)
                failed.add(item.stem)
                self.progress.judge_progress(step, planned.name, number, len(items))
                continue
            self._collect(step, planned.name, item.stem, ctx, item.scores)
            verdicts[item.stem] = verdict
            self.progress.judge_progress(step, planned.name, number, len(items))
        return verdicts, failed

    def _ask_group_judge(
        self, step: str, planned: PlannedTool, items: list[_Item], stats: StepStats
    ) -> tuple[dict[str, Verdict], set[str]]:
        verdicts: dict[str, Verdict] = {}
        failed: set[str] = set()
        if not items:
            return verdicts, failed
        try:
            ctx = self._context(planned.name, "", "", step)
            inputs = [self._judge_input(i) for i in items]
            watched = [p for i in items for p in (i.current, *self.source_files(i.stem))]
            result = self._guarded(
                planned.name, watched, lambda: planned.tool.judge_group(inputs, ctx)
            )
            if not isinstance(result, Mapping):
                raise PhotoError(
                    f"judge {planned.name!r} must return a mapping of stem to Verdict "
                    f"(got {type(result).__name__})"
                )
        except Exception as exc:
            for item in items:
                self.fail(stats, step, item.stem, exc)
                failed.add(item.stem)
            return verdicts, failed
        self.progress.judge_progress(step, planned.name, len(items), len(items))
        for item in items:
            verdict = result.get(item.stem)
            if isinstance(verdict, Verdict):
                verdicts[item.stem] = verdict
            else:
                self.fail(
                    stats, step, item.stem, PhotoError(f"judge {planned.name!r} gave no verdict")
                )
                failed.add(item.stem)
        return verdicts, failed

    def _note_verdict(self, step: str, name: str, item: _Item, verdict: Verdict) -> None:
        item.scores.update(verdict.scores)
        if verdict.scores:
            self.report.scores.setdefault(item.stem, {}).update(verdict.scores)
        if verdict.details:
            self.report.add_applied(item.stem, step, name, dict(verdict.details))
        for text in verdict.hints:
            self._add_hint(step, name, item.stem, text)

    def _reject(self, step: str, name: str, item: _Item, verdict: Verdict, folder: Path) -> None:
        """Link the photo's input into `_rejected/`; at a selection step also the camera JPEG
        of a RAW (so that either file restores the photo)."""
        files = [item.working]
        if step in SELECTION_STEPS and kind_of(item.working) == "raw":
            previews = [p for p in self.source_files(item.stem) if kind_of(p) == "jpeg"]
            files.extend(previews[:1])
        publish_rejected(folder, item.stem, files)
        self.report.new_rejections.append(
            RejectedEntry(
                photo=item.stem,
                step=step,
                tool=name,
                reason=verdict.reason,
                scores=dict(item.scores),
                since=datetime.now().astimezone().isoformat(timespec="seconds"),
            )
        )
        log.info("%s: rejected by %s/%s: %s", item.stem, step, name, verdict.reason)

    @staticmethod
    def _guarded(name: str, files: Sequence[Path], call: Callable[[], Any]) -> Any:
        """Run a tool or judge call; fail if it changed any of the files it was given (a
        tool must never write to its input, e.g. through a symlink to an original)."""
        before = snapshot(files)
        outcome = call()
        after = snapshot(files)
        gone = sorted(Path(key).name for key, state in before.items() if state and not after[key])
        if gone:  # deleted while the tool ran (say, by the user): not the tool's doing
            raise PhotoError(f"source file disappeared during processing: {', '.join(gone)}")
        if any(state and state != before[key] for key, state in after.items()):
            raise PhotoError(f"tool {name!r} modified its input (tools must write new files)")
        return outcome

    # ------------------------------------------------------- context and report
    def _context(self, tool_name: str, stem: str, kind: str, step: str) -> ToolContext:
        return ToolContext(
            photo_id=stem,
            step=step,
            options=dict(self.config.options.get(tool_name, {})),
            input_kind=kind,
            source_files=self.source_files(stem) if stem else [],
            logger=logging.getLogger(f"nightlab.tool.{tool_name}"),
            skin=self.config.skin,
        )

    def _collect(
        self, step: str, name: str, stem: str, ctx: ToolContext, scores: dict[str, float]
    ) -> None:
        """Take over the scores and hints a tool reported through its context."""
        scores.update(ctx.scores)
        if ctx.scores:
            self.report.scores.setdefault(stem, {}).update(ctx.scores)
        if ctx.applied and stem:
            self.report.add_applied(stem, step, name, ctx.applied)
        for text in ctx.hints:
            self._add_hint(step, name, stem, text)

    def _add_hint(self, step: str, tool: str, stem: str, text: str) -> None:
        """Record a hint unless hints are switched off (for all steps or for this one)."""
        steps = self.config.hint_steps
        if self.config.hints_enabled and (steps is None or step in steps):
            self.report.hints.append(HintEntry(stem, step, tool, text))


def _empty_dir(folder: Path) -> None:
    """Remove everything a tool wrote into its output folder (before a second try)."""
    for path in folder.iterdir():
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)

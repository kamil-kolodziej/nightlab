"""Run report: per-step statistics, JSON output and table rendering."""

import json
import math
import os
import tempfile
import unicodedata
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from nightlab.tools.base import umask_mode
from nightlab.vlm.records import VlmReport

REPORT_VERSION = 2

#: Rejection and hint lists on the console show at most this many lines.
CONSOLE_LIST_LIMIT = 10

COLUMNS = ("step", "tool", "done", "new", "rejected", "waiting", "errors")

#: What the tools applied, by photo, step and tool.
Applied = dict[str, dict[str, dict[str, dict[str, Any]]]]


def read_last_run(report_path: Path) -> dict[str, Any]:
    """The `last_run` section of a report file; {} if the file does not exist.

    Raises OSError/ValueError/TypeError if the file exists but cannot be understood.
    """
    if not report_path.is_file():
        return {}
    data = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("unexpected structure")
    section = data.get("last_run", {})
    if not isinstance(section, dict):
        raise ValueError("unexpected structure")
    return section


def escape_control(text: str, keep_newlines: bool = False) -> str:
    """Make `text` safe to print: control and format characters (escape sequences, bidi
    overrides, ...) are replaced by `\\xNN` / `\\uNNNN` escapes. `report.json` keeps raw values."""
    out = []
    for char in text:
        if char == "\n" and keep_newlines:
            out.append(char)
        elif unicodedata.category(char).startswith("C"):
            code = ord(char)
            out.append(f"\\x{code:02x}" if code < 0x100 else f"\\u{code:04x}")
        else:
            out.append(char)
    return "".join(out)


@dataclass
class StepStats:
    step: str
    tool: str
    done: int = 0
    #: photos processed in this run; None where not applicable (import)
    new: int | None = 0
    #: photos rejected in this step during this run; None where unknown (dry run of judges)
    rejected: int | None = 0
    #: photos waiting at a manual gate; None where not applicable
    waiting: int | None = 0
    errors: int = 0


@dataclass(frozen=True)
class PhotoProblem:
    step: str
    photo: str
    message: str


@dataclass(frozen=True)
class RejectedEntry:
    """A photo rejected by a judge."""

    photo: str
    step: str
    tool: str
    reason: str
    scores: dict[str, float] = field(default_factory=dict)
    since: str = ""


@dataclass(frozen=True)
class HintEntry:
    photo: str
    step: str
    tool: str
    text: str


@dataclass
class RunReport:
    steps: list[StepStats] = field(default_factory=list)
    problems: list[PhotoProblem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    dry_run: bool = False
    interrupted: bool = False
    #: why the run was stopped as a whole (a full disk), if it was
    stopped: str | None = None
    started: datetime = field(default_factory=lambda: datetime.now().astimezone())
    #: the current set of rejected photos (carried over from earlier runs, see the engine)
    rejected: dict[str, RejectedEntry] = field(default_factory=dict)
    #: photos rejected during this run
    new_rejections: list[RejectedEntry] = field(default_factory=list)
    hints: list[HintEntry] = field(default_factory=list)
    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    #: what the tools applied, by photo, step and tool (`last_run.applied`)
    applied: Applied = field(default_factory=dict)
    #: the hints of the earlier runs, kept when a run is resumed (they are in the report)
    carried_hints: list[HintEntry] = field(default_factory=list)
    #: what the run did with the vision-language model; None if no tool needed it
    vlm: VlmReport | None = None
    #: the data of the earlier runs; merged with the data of this run when the report is
    #: written (the merge needs to know what this run has written, so it cannot be done
    #: when the run begins)
    previous_applied: Any = None
    previous_scores: Any = None

    def add_applied(self, photo: str, step: str, tool: str, data: dict[str, Any]) -> None:
        self.applied.setdefault(photo, {}).setdefault(step, {}).setdefault(tool, {}).update(data)

    def carry_over(self, previous: Mapping[str, Any]) -> None:
        """Take over the data of an earlier run, so that a resumed run does not lose it.

        The data is merged when the report is written (see `merged_applied`,
        `merged_scores` and `merged_hints`): the `applied` data of the earlier run stays
        for the photos that were not processed again (the data of a tool that ran again
        replaces the older one), the scores stay per score name and the hints per photo
        and step (the hints of this run replace the older ones of the same photo and step).
        """
        self.previous_applied = previous.get("applied")
        self.previous_scores = previous.get("scores")
        self.carried_hints = _hints_of(previous.get("hints"))

    def merged_applied(self) -> Applied:
        """The `applied` data of the earlier runs and of this run.

        The data of a tool that ran again replaces the older one (it is not merged with
        it), the data of the photos this run did not touch is kept.
        """
        return _merge_applied(self.previous_applied, self.applied)

    def merged_scores(self) -> dict[str, dict[str, float]]:
        """The scores of the earlier runs and of this run (per photo and score name)."""
        return _merge_scores(self.previous_scores, self.scores)

    def merged_hints(self) -> list[HintEntry]:
        """The hints of the earlier runs and of this run.

        The hints of this run replace the older ones of the same photo and step: a hint
        that is still true is kept, an outdated one is dropped.
        """
        return _merge_hints(self.carried_hints, self.hints)

    @property
    def error_count(self) -> int:
        return len(self.problems)

    @property
    def ok(self) -> bool:
        return not self.problems

    def stats(self, step: str) -> StepStats:
        for stats in self.steps:
            if stats.step == step:
                return stats
        raise KeyError(step)

    def to_dict(self) -> dict[str, Any]:
        steps = [asdict(s) for s in self.steps]
        if self.vlm is not None:
            for entry in steps:
                entry["vlm_fallbacks"] = self.vlm.fallbacks(entry["step"])
        data: dict[str, Any] = {
            "version": REPORT_VERSION,
            "last_run": {
                "started": self.started.isoformat(timespec="seconds"),
                "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
                "dry_run": self.dry_run,
                "interrupted": self.interrupted,
                "steps": steps,
                "errors": [asdict(p) for p in self.problems],
                "warnings": self.warnings,
                "hints": [asdict(h) for h in self.merged_hints()],
                "scores": self.merged_scores(),
            },
            "rejected": {
                photo: {
                    "step": entry.step,
                    "tool": entry.tool,
                    "reason": entry.reason,
                    "scores": entry.scores,
                    "since": entry.since,
                }
                for photo, entry in sorted(self.rejected.items())
            },
        }
        last: dict[str, Any] = data["last_run"]
        if self.stopped is not None:
            last["stopped"] = self.stopped
        applied = self.merged_applied()
        if applied:
            last["applied"] = applied
        if self.vlm is not None:
            last["vlm"] = self.vlm.to_dict()
        return data

    def write_json(self, path: Path) -> None:
        """Write the report atomically."""
        fd, tmp_name = tempfile.mkstemp(prefix=".report-", dir=path.parent)
        try:
            os.fchmod(fd, umask_mode())  # mkstemp creates 0600
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.to_dict(), handle, indent=2, ensure_ascii=False, allow_nan=False)
                handle.write("\n")
            os.replace(tmp_name, path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def render_table(self) -> str:
        """Plain-text summary table: step, tool, done, new, waiting, errors."""

        def cell(value: object) -> str:
            return "-" if value is None else str(value)

        columns = list(COLUMNS) + (["vlm"] if self.vlm is not None else [])
        rows = [columns] + [
            [
                s.step,
                escape_control(s.tool),
                cell(s.done),
                cell(s.new),
                ("-" if s.step == "import" else "?") if s.rejected is None else str(s.rejected),
                cell(s.waiting),
                cell(s.errors),
                *(
                    []
                    if self.vlm is None
                    else ["-" if s.step == "import" else str(self.vlm.fallbacks(s.step))]
                ),
            ]
            for s in self.steps
        ]
        widths = [max(len(row[i]) for row in rows) for i in range(len(columns))]
        lines = []
        for row in rows:
            parts = [
                row[i].ljust(widths[i]) if i < 2 else row[i].rjust(widths[i])
                for i in range(len(columns))
            ]
            lines.append("  ".join(parts).rstrip())
        return "\n".join(lines)

    def render_problems(self) -> str:
        """The per-photo errors for the console (control characters escaped)."""
        if not self.problems:
            return ""
        lines = [f"{self.error_count} error(s):"]
        for problem in self.problems:
            lines.append(
                "  " + escape_control(f"{problem.step}: {problem.photo}: {problem.message}")
            )
        return "\n".join(lines)

    def render(self, show_hints: bool = True) -> str:
        """The summary table plus the rejected/hints lists (each limited to 10 lines)."""
        parts = [self.render_table()]
        if self.new_rejections:
            rows = [
                (
                    escape_control(e.photo),
                    escape_control(f"{e.step}/{e.tool}"),
                    escape_control(e.reason),
                )
                for e in self.new_rejections
            ]
            parts.append(_render_list(f"rejected this run ({len(rows)}):", rows))
        if show_hints and self.hints:
            rows = [
                (
                    escape_control(h.photo),
                    escape_control(f"{h.step}/{h.tool}"),
                    escape_control(h.text),
                )
                for h in self.hints
            ]
            parts.append(_render_list(f"hints ({len(rows)}):", rows))
        if self.vlm is not None and self.vlm.problems:
            rows = [
                (
                    escape_control(p.photo),
                    escape_control(f"{p.step}/{p.tool}"),
                    escape_control(
                        f"attempt {p.attempt}: {p.detail} -> "
                        + ("fell back: " if p.fallback else "")
                        + p.action
                    ),
                )
                for p in self.vlm.problems
            ]
            parts.append(_render_list(f"vlm problems ({len(rows)}):", rows))
        if self.rejected:
            parts.append(
                f"rejected in total: {len(self.rejected)} (see .nightlab/report.json; "
                "move a file from _rejected/ into its step folder to restore)"
            )
        return "\n".join(parts)


def _render_list(title: str, rows: list[tuple[str, str, str]]) -> str:
    shown = rows[:CONSOLE_LIST_LIMIT]
    photo_width = max(len(row[0]) for row in shown)
    tool_width = max(len(row[1]) for row in shown)
    lines = [title]
    for photo, tool, text in shown:
        lines.append(f"  {photo.ljust(photo_width)}  {tool.ljust(tool_width)}  {text}".rstrip())
    if len(rows) > len(shown):
        lines.append(f"  ... {len(rows) - len(shown)} more in report.json")
    return "\n".join(lines)


def _merge_applied(previous: Any, current: Applied) -> Applied:
    """The applied data of two runs, per photo, step and tool.

    The data of a tool that ran again replaces the older data of that tool; the photos and
    the steps of the earlier run stay.
    """
    merged: Applied = {}
    for source in (previous, current):
        if not isinstance(source, dict):
            continue
        for photo, steps in source.items():
            if not isinstance(steps, dict):
                continue
            photo_entry = merged.setdefault(str(photo), {})
            for step, tools in steps.items():
                if not isinstance(tools, dict):
                    continue
                step_entry = photo_entry.setdefault(str(step), {})
                for tool, data in tools.items():
                    if isinstance(data, dict):
                        step_entry[str(tool)] = dict(data)
    return merged


def _merge_scores(
    previous: Any, current: dict[str, dict[str, float]]
) -> dict[str, dict[str, float]]:
    """The scores of two runs, per photo and score name (the newer value wins)."""
    merged: dict[str, dict[str, float]] = {}
    if isinstance(previous, dict):
        for photo, scores in previous.items():
            if not isinstance(scores, dict):
                continue
            kept = {
                str(name): float(value)
                for name, value in scores.items()
                if isinstance(value, int | float)
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            }
            if kept:
                merged[str(photo)] = kept
    for photo, scores in current.items():
        merged.setdefault(photo, {}).update(scores)
    return merged


def _merge_hints(previous: list[HintEntry], current: list[HintEntry]) -> list[HintEntry]:
    """The hints of the earlier runs, without the ones this run replaces.

    A hint of an earlier run is kept unless this run has hints for the same photo and
    step: then the older ones are outdated.
    """
    fresh = {(hint.photo, hint.step) for hint in current}
    kept = [hint for hint in previous if (hint.photo, hint.step) not in fresh]
    return kept + list(current)


def _hints_of(raw: Any) -> list[HintEntry]:
    """The hints of a stored report (the ones that cannot be understood are dropped)."""
    if not isinstance(raw, list):
        return []
    hints = (_hint_entry(item) for item in raw)
    return [hint for hint in hints if hint is not None]


def _hint_entry(raw: Any) -> HintEntry | None:
    """A hint of a stored report, or None if it cannot be understood."""
    if not isinstance(raw, dict):
        return None
    try:
        return HintEntry(
            photo=str(raw["photo"]),
            step=str(raw["step"]),
            tool=str(raw["tool"]),
            text=str(raw["text"]),
        )
    except (KeyError, TypeError):
        return None

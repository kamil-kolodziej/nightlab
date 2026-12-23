"""Run report: per-step statistics, JSON output and table rendering."""

import json
import os
import tempfile
import unicodedata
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
    applied: dict[str, dict[str, dict[str, dict[str, Any]]]] = field(default_factory=dict)
    #: what the run did with the vision-language model; None if no tool needed it
    vlm: VlmReport | None = None

    def add_applied(self, photo: str, step: str, tool: str, data: dict[str, Any]) -> None:
        self.applied.setdefault(photo, {}).setdefault(step, {}).setdefault(tool, {}).update(data)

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
                "hints": [asdict(h) for h in self.hints],
                "scores": self.scores,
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
        if self.applied:
            last["applied"] = self.applied
        if self.vlm is not None:
            last["vlm"] = self.vlm.to_dict()
        return data

    def write_json(self, path: Path) -> None:
        """Write the report atomically (the content is fsynced before the rename)."""
        fd, tmp_name = tempfile.mkstemp(prefix=".report-", dir=path.parent)
        try:
            os.fchmod(fd, umask_mode())  # mkstemp creates 0600
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.to_dict(), handle, indent=2, ensure_ascii=False, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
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

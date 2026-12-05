"""Run report: per-step statistics, JSON output and table rendering."""

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nightlab.tools.base import umask_mode

COLUMNS = ("step", "tool", "done", "new", "waiting", "errors")


@dataclass
class StepStats:
    step: str
    tool: str
    done: int = 0
    #: photos processed in this run; None where not applicable (import)
    new: int | None = 0
    #: photos waiting at a manual gate; None where not applicable
    waiting: int | None = 0
    errors: int = 0


@dataclass(frozen=True)
class PhotoProblem:
    step: str
    photo: str
    message: str


@dataclass
class RunReport:
    steps: list[StepStats] = field(default_factory=list)
    problems: list[PhotoProblem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    dry_run: bool = False
    interrupted: bool = False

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
        return {
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "dry_run": self.dry_run,
            "interrupted": self.interrupted,
            "steps": [asdict(s) for s in self.steps],
            "errors": [asdict(p) for p in self.problems],
            "warnings": self.warnings,
        }

    def write_json(self, path: Path) -> None:
        """Write the report atomically."""
        fd, tmp_name = tempfile.mkstemp(prefix=".report-", dir=path.parent)
        try:
            os.fchmod(fd, umask_mode())  # mkstemp creates 0600
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.to_dict(), handle, indent=2, ensure_ascii=False)
                handle.write("\n")
            os.replace(tmp_name, path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def render_table(self) -> str:
        """Plain-text summary table: step, tool, done, new, waiting, errors."""

        def cell(value: object) -> str:
            return "-" if value is None else str(value)

        rows = [list(COLUMNS)] + [
            [s.step, s.tool, cell(s.done), cell(s.new), cell(s.waiting), cell(s.errors)]
            for s in self.steps
        ]
        widths = [max(len(row[i]) for row in rows) for i in range(len(COLUMNS))]
        lines = []
        for row in rows:
            parts = [
                row[i].ljust(widths[i]) if i < 2 else row[i].rjust(widths[i])
                for i in range(len(COLUMNS))
            ]
            lines.append("  ".join(parts).rstrip())
        return "\n".join(lines)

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

from nightlab.fileops import umask_mode
from nightlab.vlm.records import VlmReport

REPORT_VERSION = 2

#: Rejection and hint lists on the console show at most this many lines.
CONSOLE_LIST_LIMIT = 10

COLUMNS = ("step", "tool", "done", "new", "rejected", "waiting", "errors")

HINT_FIELDS = ("photo", "step", "tool", "text")

GROUP_KINDS = ("series", "duplicates")


def read_last_run(report_path: Path) -> tuple[dict[str, Any], int]:
    """What a report file's `last_run` section says about hints, scores and applied data, as
    clean data (see `clean_last_run`), plus its `groups` (`clean_groups`), and the number of
    entries that had to be dropped.
    ({}, 0) if there is no file or no such section.

    Raises OSError/ValueError (and RecursionError for a hostile file) if the file exists but
    cannot be understood.
    """
    if not report_path.is_file():
        return {}, 0
    data = json.loads(report_path.read_text(encoding="utf-8"))
    section = data.get("last_run", {}) if isinstance(data, dict) else None
    if not isinstance(section, dict):
        raise ValueError("unexpected structure")
    clean, dropped = clean_last_run(section)
    clean["groups"], lost = clean_groups(data.get("groups"))
    return clean, dropped + lost


def clean_last_run(section: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
    """The `applied`, `scores`, `score_steps` and `hints` of a stored `last_run` without what
    does not fit (wrong types, scores that are not finite numbers, applied data that cannot be
    written again), and how many entries were dropped. A missing key is not a drop."""
    dropped = 0

    def table(key: str) -> dict[str, Any]:
        nonlocal dropped
        raw = section.get(key)
        if raw is None:
            return {}
        if not isinstance(raw, dict):
            dropped += 1
            return {}
        return raw

    applied: dict[str, dict[str, dict[str, Any]]] = {}
    for photo, steps in table("applied").items():
        if not isinstance(steps, dict):
            dropped += 1
            continue
        for step, tools in steps.items():
            if not isinstance(tools, dict):
                dropped += 1
                continue
            for tool, data in tools.items():
                if _writable(data):
                    applied.setdefault(photo, {}).setdefault(step, {})[tool] = data
                else:
                    dropped += 1
    scores: dict[str, dict[str, float]] = {}
    for photo, named in table("scores").items():
        if not isinstance(named, dict):
            dropped += 1
            continue
        for name, value in named.items():
            number = _finite(value)
            if number is None:
                dropped += 1
            else:
                scores.setdefault(photo, {})[name] = number
    score_steps: dict[str, dict[str, str]] = {}
    for photo, named in table("score_steps").items():
        if not isinstance(named, dict):
            dropped += 1
            continue
        for name, step in named.items():
            if isinstance(step, str):
                score_steps.setdefault(photo, {})[name] = step
            else:
                dropped += 1
    hints: list[dict[str, str]] = []
    raw_hints = section.get("hints")
    if raw_hints is not None and not isinstance(raw_hints, list):
        raw_hints = []
        dropped += 1
    for raw in raw_hints or []:
        fields = {key: raw.get(key) for key in HINT_FIELDS} if isinstance(raw, dict) else {}
        if fields and all(isinstance(value, str) for value in fields.values()):
            hints.append(fields)  # type: ignore[arg-type]
        else:
            dropped += 1
    clean = {"applied": applied, "scores": scores, "score_steps": score_steps, "hints": hints}
    return clean, dropped


def clean_groups(raw: Any) -> tuple[dict[str, dict[str, Any]], int]:
    """The group records of a stored `groups` section that fit (see `group_record`), and how
    many entries were dropped. A missing section is not a drop."""
    if raw is None:
        return {}, 0
    if not isinstance(raw, dict):
        return {}, 1
    groups: dict[str, dict[str, Any]] = {}
    for key, record in raw.items():
        if _is_group_record(record):
            groups[key] = record
    return groups, len(raw) - len(groups)


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_group_record(record: Any) -> bool:
    return (
        isinstance(record, dict)
        and all(
            isinstance(record.get(name), str)
            for name in ("kind", "step", "tool", "best", "run_started")
        )
        and record["kind"] in GROUP_KINDS
        and _is_str_list(record.get("members"))
        and record["best"] in record["members"]
        and _is_str_list(record.get("kept"))
        and isinstance(record.get("reasons"), dict)
        and all(isinstance(r, str) for r in record["reasons"].values())
    )


def _finite(value: Any) -> float | None:
    """`value` as a finite float; None for anything else (a bool, text, NaN, a huge integer)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _writable(data: Any) -> bool:
    """Whether `data` can be written to `report.json` (no NaN or infinity anywhere in it)."""
    try:
        json.dumps(data, allow_nan=False)
    except (ValueError, TypeError, RecursionError):
        return False
    return True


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
    #: the step that produced each score, by photo and score name (`last_run.score_steps`)
    score_steps: dict[str, dict[str, str]] = field(default_factory=dict)
    #: the series and duplicate groups judged in this run, by `"<kind>:<group key>"`
    groups: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: what the tools applied, by photo, step and tool (`last_run.applied`)
    applied: dict[str, dict[str, dict[str, dict[str, Any]]]] = field(default_factory=dict)
    #: what the run did with the vision-language model; None if no tool needed it
    vlm: VlmReport | None = None
    #: the clean data of the previous report (`clean_last_run`); what it says about photos and
    #: steps this run did not take up is kept (see `processed`)
    previous: dict[str, Any] = field(default_factory=dict)
    #: the (photo, step) pairs this run took up: whatever the previous report says about
    #: them is replaced by what this run found, even if that is nothing
    processed: set[tuple[str, str]] = field(default_factory=set)

    def add_scores(self, photo: str, step: str, scores: Mapping[str, float]) -> None:
        if not scores:
            return
        self.scores.setdefault(photo, {}).update(scores)
        self.score_steps.setdefault(photo, {}).update(dict.fromkeys(scores, step))

    def add_applied(self, photo: str, step: str, tool: str, data: dict[str, Any]) -> None:
        self.applied.setdefault(photo, {}).setdefault(step, {}).setdefault(tool, {}).update(data)

    def add_group_member(
        self, step: str, tool: str, photo: str, details: Mapping[str, Any], reason: str
    ) -> bool:
        """Record what a judge's `details` say about the group `photo` belongs to (the keys
        of `tools.ranking.group_details`); `reason` is why the photo was rejected, if it was.
        False, and nothing recorded, if the details do not describe a group."""
        record: dict[str, Any] = {
            "kind": details.get("group_kind"),
            "step": step,
            "tool": tool,
            "members": details.get("members"),
            "kept": details.get("kept"),
            "best": details.get("best"),
            "reasons": {},
            "run_started": self.started.isoformat(timespec="seconds"),
        }
        key = details.get("group_key")
        if not isinstance(key, str) or not _is_group_record(record):
            return False
        # the key alone is not unique: a series and a duplicates group can start with one photo
        name = f"{record['kind']}:{key}"
        group = self.groups.get(name)
        # a later judge with the same key replaces the record; `best` is not compared, as the
        # members of one `vlm_series` group name the best of their own scene
        if group is None or any(
            group[part] != record[part] for part in ("step", "tool", "members", "kept")
        ):
            group = self.groups[name] = record
        if reason:
            group["reasons"][photo] = reason
        return True

    def merged_groups(self) -> dict[str, dict[str, Any]]:
        """The groups of the previous report that this run did not judge again, and those it did.
        A photo processed again in the step of a previous group leaves that group. A previous
        group whose key this run uses moves to the key of its first remaining member, unless
        that key is taken."""
        merged = dict(self.groups)
        moved = {}
        for key, record in self.previous.get("groups", {}).items():
            if (left := self._without_processed(record)) is None:
                continue
            if key in self.groups:
                moved[f"{left['kind']}:{left['members'][0]}"] = left
            else:
                merged[key] = left
        return dict(sorted({**moved, **merged}.items()))

    def _without_processed(self, record: dict[str, Any]) -> dict[str, Any] | None:
        """`record` without the members processed again in its step. None if that removes its
        `best` or leaves fewer than two members."""
        gone = {name for name in record["members"] if (name, record["step"]) in self.processed}
        if not gone:
            return record
        members = [name for name in record["members"] if name not in gone]
        if record["best"] in gone or len(members) < 2:
            return None
        return {
            **record,
            "members": members,
            "kept": [name for name in record["kept"] if name not in gone],
            "reasons": {n: r for n, r in record["reasons"].items() if n not in gone},
        }

    def mark_processed(self, photo: str, step: str) -> None:
        """This run takes up `photo` in `step`: its data for that pair replaces the previous."""
        self.processed.add((photo, step))

    def merged_applied(self) -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
        """`applied` of this run plus what the previous report has for pairs not processed."""
        merged: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
        for photo, steps in self.previous.get("applied", {}).items():
            kept = {
                step: tools for step, tools in steps.items() if (photo, step) not in self.processed
            }
            if kept:
                merged[photo] = kept
        for photo, steps in self.applied.items():
            merged.setdefault(photo, {}).update(steps)
        return merged

    def merged_scores(self) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, str]]]:
        """The scores of this run and those of the previous report, with the step that
        produced each. A previous score is dropped if this run took up its step again, or, when
        its step is unknown (a report of 0.6.0 or older), if it took up the photo in any step."""
        scores: dict[str, dict[str, float]] = {}
        steps: dict[str, dict[str, str]] = {}
        photos = {photo for photo, _ in self.processed}
        before = self.previous.get("score_steps", {})
        for photo, named in self.previous.get("scores", {}).items():
            for name, value in named.items():
                step = before.get(photo, {}).get(name)
                if (photo, step) in self.processed or (step is None and photo in photos):
                    continue
                scores.setdefault(photo, {})[name] = value
                if step is not None:
                    steps.setdefault(photo, {})[name] = step
        for photo, new in self.scores.items():
            scores.setdefault(photo, {}).update(new)
            steps.setdefault(photo, {}).update(self.score_steps.get(photo, {}))
        return scores, steps

    def merged_hints(self) -> list[HintEntry]:
        """The hints of this run plus those of the previous report for pairs not processed."""
        kept = [
            HintEntry(**raw)
            for raw in self.previous.get("hints", [])
            if (raw["photo"], raw["step"]) not in self.processed
        ]
        return kept + self.hints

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
        scores, score_steps = self.merged_scores()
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
                "scores": scores,
                "score_steps": score_steps,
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
        groups = self.merged_groups()
        if groups:
            data["groups"] = groups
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

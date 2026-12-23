"""Tool protocols and the context passed to tools."""

import copy
import json
import logging
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable


class PhotoError(Exception):
    """Raise from a tool to fail the current photo with a clear message.

    The photo stays at its position, other photos continue and the run exits with 1.
    Any other exception is treated the same way.
    """


@dataclass
class ToolContext:
    """Per-photo information handed to a tool."""

    photo_id: str
    options: dict[str, Any] = field(default_factory=dict)
    input_kind: str = ""
    source_files: list[Path] = field(default_factory=list)
    logger: logging.Logger = field(default_factory=lambda: logging.getLogger("nightlab.tool"))
    #: scores reported through `add_score` (later calls with the same name overwrite)
    scores: dict[str, float] = field(default_factory=dict)
    #: hints reported through `add_hint`, in order
    hints: list[str] = field(default_factory=list)
    #: the step the tool runs in
    step: str = ""
    #: what the tool applied or decided, reported through `add_applied` (kept in the report)
    applied: dict[str, Any] = field(default_factory=dict)

    def add_score(self, name: str, value: float) -> None:
        """Report a numeric score for this photo (shown in the report, passed to later tools)."""
        number = float(value)
        if not name or not math.isfinite(number):
            raise ValueError(f"invalid score {name!r}={value!r}: needs a name and a finite number")
        self.scores[name] = number

    def add_applied(self, data: Mapping[str, Any]) -> None:
        """Report the parameters the tool applied (or the decisions it made) for this photo.

        The data must be JSON-serialisable; it appears in `report.json` under
        `last_run.applied`.
        """
        self.applied.update(json_data(data))

    def add_hint(self, text: str) -> None:
        """Report a short, human-readable remark about this photo."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"a hint must be a non-empty string (got {text!r})")
        self.hints.append(text)


def json_data(data: Mapping[str, Any]) -> dict[str, Any]:
    """A deep, JSON-normalised copy of `data` (ValueError if it is not JSON data)."""
    try:
        text = json.dumps(dict(data), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"data must be JSON-serialisable without NaN or infinity: {exc}") from exc
    loaded: dict[str, Any] = json.loads(text)
    return copy.deepcopy(loaded)


@dataclass(frozen=True)
class Verdict:
    """The outcome of a judge for one photo."""

    keep: bool
    reason: str = ""
    scores: Mapping[str, float] = field(default_factory=dict)
    hints: Sequence[str] = ()
    #: JSON data about the decision (a model's reasons, ...), kept in the report
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.keep and not self.reason.strip():
            raise ValueError("a verdict that rejects a photo needs a reason")
        scores = {k: float(v) for k, v in self.scores.items()}
        if not all(math.isfinite(v) for v in scores.values()):
            raise ValueError("verdict scores must be finite numbers")
        object.__setattr__(self, "scores", MappingProxyType(scores))
        hints = tuple(self.hints)
        if not all(isinstance(hint, str) for hint in hints):
            raise ValueError("verdict hints must be strings")
        object.__setattr__(self, "hints", hints)
        object.__setattr__(self, "details", MappingProxyType(json_data(self.details)))


@dataclass(frozen=True)
class JudgeInput:
    """What a judge sees of one photo."""

    stem: str
    working_file: Path
    kind: str
    source_files: Sequence[Path]
    #: scores reported by earlier tools of the same step
    scores: Mapping[str, float]


@runtime_checkable
class Tool(Protocol):
    """A processing tool for steps 2-9."""

    name: str
    steps: frozenset[str]
    accepts: frozenset[str]
    produces: str | None

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        """Return error messages for invalid options (empty list if valid)."""
        ...

    # Optional, for every tool and judge: `requires_packages`, `requires_programs` and
    # `requires_models` (tuples of names) declare what the tool always needs, and
    # `requirements_for(options) -> {"packages": ..., "programs": ..., "models": ...}` adds
    # needs that depend on its options. A failing `requirements_for` is a configuration error.

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        """Write a new file into `out_dir` and return its path.

        Contract: never modify `input_path`; the returned file must be a regular file
        located directly inside `out_dir`. Returning any other path (for example the
        input itself) is an error for that photo and the file is left untouched.
        """
        ...


@runtime_checkable
class ImportTool(Protocol):
    """A tool for the import step."""

    name: str
    steps: frozenset[str]
    needs_input: bool

    def validate_options(self, options: dict[str, Any]) -> list[str]: ...

    def run_import(self, input_dir: Path, import_dir: Path, ctx: ToolContext) -> list[Path]:
        """Bring files from `input_dir` into `import_dir`; return created paths."""
        ...


@runtime_checkable
class SingleJudge(Protocol):
    """A judge that evaluates one photo at a time (`group = False`).

    It never writes image files. It may also declare the optional attributes
    `requires_packages`, `requires_programs` and `requires_models` (tuples of names),
    which are checked before a run.
    """

    name: str
    steps: frozenset[str]
    accepts: frozenset[str]
    group: bool

    def validate_options(self, options: dict[str, Any]) -> list[str]: ...

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict: ...


@runtime_checkable
class GroupJudge(Protocol):
    """A judge that evaluates all candidates of a step at once (`group = True`).

    `judge_group` must return a verdict for every photo, keyed by stem. A group judge
    reports scores and hints through its `Verdict`s only: `ctx.add_score` and
    `ctx.add_hint` belong to no photo and are ignored. It may declare the optional
    `requires_packages`, `requires_programs` and `requires_models` attributes.
    """

    name: str
    steps: frozenset[str]
    accepts: frozenset[str]
    group: bool

    def validate_options(self, options: dict[str, Any]) -> list[str]: ...

    def judge_group(
        self, photos: Sequence[JudgeInput], ctx: ToolContext
    ) -> Mapping[str, Verdict]: ...


Judge = SingleJudge | GroupJudge


def is_import_tool(tool: object) -> bool:
    return hasattr(tool, "run_import")


def is_judge(tool: object) -> bool:
    """A judge declares `group` and implements `judge` (single) or `judge_group` (group)."""
    return hasattr(tool, "group") and (hasattr(tool, "judge") or hasattr(tool, "judge_group"))


def judge_problem(tool: object) -> str | None:
    """Why a judge is declared inconsistently (`group` vs. its method), or None."""
    if not is_judge(tool):
        return None
    if getattr(tool, "group", False):
        if not hasattr(tool, "judge_group"):
            return "declares group = True but has no judge_group() method"
    elif not hasattr(tool, "judge"):
        return "declares group = False but has no judge() method"
    return None


def tool_type(tool: object) -> str:
    """`import`, `judge` or `tool` (processing tool)."""
    if is_import_tool(tool):
        return "import"
    return "judge" if is_judge(tool) else "tool"


def check_unknown_options(options: dict[str, Any], allowed: Collection[str]) -> list[str]:
    """Helper: one error per option key not in `allowed`."""
    return [
        f"unknown option {key!r} (allowed: {', '.join(sorted(allowed)) or 'none'})"
        for key in options
        if key not in allowed
    ]


def usable_rank_keys(
    tool: str, rank_by: Sequence[str], scores: Mapping[str, Mapping[str, float]]
) -> tuple[list[str], str | None]:
    """Helper: the `rank_by` keys that every photo (stem -> scores) has, and a short hint
    naming the keys dropped because only some photos lack them, with those photos. A key that
    no photo has (no earlier tool scores it) is dropped without a hint."""
    keys = [key for key in rank_by if all(key in own for own in scores.values())]
    parts = []
    for key in rank_by:
        if key not in keys and any(key in own for own in scores.values()):
            names = sorted(stem for stem, own in scores.items() if key not in own)
            shown = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
            parts.append(f"{key} (missing for {shown})")
    if not parts:
        return keys, None
    return keys, f"{tool}: rank_by not used: {'; '.join(parts)}"


def umask_mode() -> int:
    """File mode for newly created user-facing files: 0o666 minus the process umask."""
    import os

    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask


def is_nan(value: object) -> bool:
    """Is `value` a float NaN? (`math.isnan` raises OverflowError for huge integers.)"""
    return isinstance(value, float) and math.isnan(value)


def check_number(
    options: dict[str, Any],
    key: str,
    low: float,
    high: float,
    integer: bool = False,
    low_open: bool = False,
) -> list[str]:
    """One error if `options[key]` is present but not a number (a whole number with `integer`)
    from `low` to `high` (`low` excluded with `low_open`); a missing key is fine."""
    if key not in options:
        return []
    value = options[key]
    ok = (
        not isinstance(value, bool)
        and isinstance(value, int if integer else int | float)
        and not (isinstance(value, float) and math.isnan(value))
        and (low < value if low_open else low <= value)
        and value <= high
    )
    if ok:
        return []
    kind = "a whole number" if integer else "a number"
    if low_open:
        return [f"{key} must be {kind} above {low:g} and at most {high:g}"]
    return [f"{key} must be {kind} from {low:g} to {high:g}"]

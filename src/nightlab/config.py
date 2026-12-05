"""Pipeline configuration: loading, parsing and validation."""

import tomllib
from dataclasses import dataclass, field
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any, Literal

from nightlab.registry import Registry
from nightlab.steps import STEPS
from nightlab.tools.base import is_import_tool

StepKind = Literal["none", "manual", "tools"]

#: Steps whose tools must be able to handle the kind that arrives (strict chain check).
STRICT_STEPS = frozenset({"export", "deliver"})


class ConfigError(Exception):
    """One or more configuration problems."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class StepSpec:
    step: str
    kind: StepKind
    tools: tuple[str, ...] = ()


@dataclass
class PipelineConfig:
    steps: dict[str, StepSpec]
    options: dict[str, Any] = field(default_factory=dict)
    parse_errors: list[str] = field(default_factory=list)


def default_config_path() -> Path:
    """Path of the built-in default pipeline (package data)."""
    resource = files("nightlab").joinpath("default_pipeline.toml")
    with as_file(resource) as path:
        return Path(path)


def resolve_config_path(explicit: Path | None, job_snapshot: Path | None) -> Path:
    """Config resolution order: explicit path, job snapshot, built-in default."""
    if explicit is not None:
        return explicit
    if job_snapshot is not None and job_snapshot.is_file():
        return job_snapshot
    return default_config_path()


def load_config(path: Path) -> PipelineConfig:
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except OSError as exc:
        raise ConfigError([f"cannot read config {path}: {exc.strerror or exc}"]) from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError([f"invalid TOML in {path}: {exc}"]) from exc
    return parse_config(data)


def parse_config(data: dict[str, Any]) -> PipelineConfig:
    """Turn raw TOML data into a config; structural problems go to `parse_errors`."""
    errors: list[str] = []
    raw_steps = data.get("steps", {})
    if not isinstance(raw_steps, dict):
        errors.append("[steps] must be a table")
        raw_steps = {}
    for key in raw_steps:
        if key not in STEPS:
            errors.append(f"unknown step {key!r} in [steps] (valid: {', '.join(STEPS)})")

    steps: dict[str, StepSpec] = {}
    for step in STEPS:
        if step not in raw_steps:
            steps[step] = StepSpec(step, "none")
            if step == "import":
                errors.append("step 'import' is required in [steps]")
            continue
        steps[step] = _parse_step(step, raw_steps[step], errors)

    options = data.get("options", {})
    if not isinstance(options, dict):
        errors.append("[options] must be a table")
        options = {}
    return PipelineConfig(steps, options, errors)


def _parse_step(step: str, value: Any, errors: list[str]) -> StepSpec:
    if isinstance(value, str):
        if value == "none":
            return StepSpec(step, "none")
        if value == "manual":
            return StepSpec(step, "manual")
        return StepSpec(step, "tools", (value,))
    if step == "import" and isinstance(value, list):
        errors.append("step 'import' must be exactly one tool name or 'manual', not a list")
        return StepSpec(step, "manual")
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        for item in value:
            if item == "manual":
                errors.append(f"step {step!r}: 'manual' must stand alone, not in a list")
            elif item == "none":
                errors.append(f"step {step!r}: 'none' is not allowed inside a list")
        tools = tuple(v for v in value if v not in ("manual", "none"))
        return StepSpec(step, "tools", tools)
    errors.append(
        f"step {step!r}: value must be 'none', 'manual', a tool name or a non-empty list of "
        f"tool names (got {value!r})"
    )
    return StepSpec(step, "none")


def validate(config: PipelineConfig, registry: Registry) -> list[str]:
    """Validate a config against a registry; return warnings or raise ConfigError."""
    errors = list(config.parse_errors)
    warnings: list[str] = []
    used: dict[str, list[Any]] = {}

    for step in STEPS:
        spec = config.steps[step]
        if (
            step == "import"
            and spec.kind == "none"
            and "step 'import' is required in [steps]" not in errors
        ):
            errors.append("step 'import' cannot be 'none'")
        if step == "deliver" and spec.kind in ("none", "manual"):
            errors.append("step 'deliver' must be a tool (e.g. 'copy'), not 'none' or 'manual'")
        for name in spec.tools:
            if registry.has(step, name):
                used.setdefault(name, []).append(registry.get(step, name))
            else:
                errors.append(_unknown_tool_message(step, name, registry))

    errors.extend(_validate_options(config, used, warnings))
    if not errors:
        errors.extend(_check_kind_chain(config, registry))
    if errors:
        raise ConfigError(errors)
    warnings.extend(registry.warnings)
    return warnings


def _unknown_tool_message(step: str, name: str, registry: Registry) -> str:
    other_steps = sorted({s for info in registry.all() if info.name == name for s in info.steps})
    available = ", ".join(registry.available(step)) or "none"
    if other_steps:
        return (
            f"tool {name!r} cannot be used in step {step!r} "
            f"(it is for: {', '.join(other_steps)}; available for {step!r}: {available})"
        )
    return f"unknown tool {name!r} in step {step!r} (available: {available})"


def _validate_options(
    config: PipelineConfig, used: dict[str, list[Any]], warnings: list[str]
) -> list[str]:
    errors: list[str] = []
    for name, table in config.options.items():
        if not isinstance(table, dict):
            errors.append(f"[options.{name}] must be a table")
            continue
        if name not in used:
            warnings.append(f"options given for tool {name!r}, which is not used in [steps]")
            continue
        seen: set[str] = set()
        for tool in used[name]:
            for message in tool.validate_options(table):
                if message not in seen:
                    seen.add(message)
                    errors.append(f"[options.{name}]: {message}")
    return errors


def _check_kind_chain(config: PipelineConfig, registry: Registry) -> list[str]:
    """Simulate the kind of a RAW photo through steps 2-9.

    A manual gate makes the kind unknown (None): the user may place any kind there, so
    the strict check for `export`/`deliver` is skipped until a tool produces a known kind.
    """
    errors: list[str] = []
    kind: str | None = "raw"
    for step in STEPS[1:]:
        spec = config.steps[step]
        if spec.kind == "manual":
            kind = None
            continue
        for name in spec.tools:
            tool = registry.get(step, name)
            if is_import_tool(tool):
                continue
            if kind is None:
                kind = tool.produces
            elif kind in tool.accepts:
                kind = tool.produces or kind
            elif step in STRICT_STEPS:
                errors.append(
                    f"step {step!r}: tool {name!r} cannot process a {kind!r} file arriving at "
                    f"this step (accepts: {', '.join(sorted(tool.accepts))}); "
                    "add a step that converts the photo (e.g. develop = 'basic')"
                )
    return errors

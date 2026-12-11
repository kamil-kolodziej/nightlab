"""Pipeline configuration: loading, parsing and validation."""

import tomllib
from dataclasses import dataclass, field, replace
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any, Literal

from nightlab.registry import Registry
from nightlab.skin_settings import SkinSettings
from nightlab.steps import STEPS
from nightlab.storage import StorageSettings, parse_storage_table
from nightlab.tools.base import is_import_tool, is_judge, is_nan
from nightlab.vlm.settings import VlmSettings, parse_vlm_table

StepKind = Literal["none", "manual", "tools"]

#: Steps whose tools must be able to handle the kind that arrives (strict chain check).
STRICT_STEPS = frozenset({"export", "deliver"})

#: The keys of the `[skin]` table: name and the range of their value.
SKIN_KEYS: dict[str, tuple[float, float]] = {
    "hue_min": (0.0, 180.0),
    "hue_max": (0.0, 180.0),
    "chroma_max": (0.01, 0.4),
    "orange_hue": (0.0, 360.0),
    "orange_span": (0.0, 90.0),
    "orange_penalty": (0.0, 0.2),
    "max_chroma_gain": (0.0, 0.2),
    "max_orange_shift": (0.0, 90.0),
    "tolerance_hue": (0.0, 20.0),
    "tolerance_chroma": (0.0, 0.05),
    "max_correct_hue": (0.0, 90.0),
    "max_correct_chroma": (0.0, 0.2),
    "monochrome_chroma": (0.0, 0.2),
}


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
    #: `[models] offline`: never use the network, not even for model downloads
    offline: bool = False
    #: `[hints] enabled`: store and print hints at all
    hints_enabled: bool = True
    #: `[hints] steps`: only hints of these steps; None = all steps
    hint_steps: tuple[str, ...] | None = None
    #: `[vlm]`: the validated table (see `vlm_settings`)
    vlm: dict[str, Any] = field(default_factory=dict)
    #: `[storage]`: what is kept on disk, TIFF compression, the free-space guard
    storage: StorageSettings = field(default_factory=StorageSettings)
    #: `[skin]`: the thresholds of the skin guard
    skin: SkinSettings = field(default_factory=SkinSettings)

    def vlm_settings(self) -> VlmSettings:
        """The settings of the local vision-language model (defaults for missing keys)."""
        return VlmSettings.from_table(self.vlm)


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
    offline = _parse_models_table(data.get("models", {}), errors)
    hints_enabled, hint_steps = _parse_hints_table(data.get("hints", {}), errors)
    vlm_table, vlm_errors = parse_vlm_table(data.get("vlm", {}))
    errors.extend(vlm_errors)
    storage, storage_errors = parse_storage_table(data.get("storage", {}))
    errors.extend(storage_errors)
    skin = _parse_skin_table(data.get("skin", {}), errors)
    return PipelineConfig(
        steps,
        options,
        errors,
        offline,
        hints_enabled,
        hint_steps,
        vlm_table if not vlm_errors else {},
        storage,
        skin,
    )


def _parse_hints_table(table: Any, errors: list[str]) -> tuple[bool, tuple[str, ...] | None]:
    if not isinstance(table, dict):
        errors.append("[hints] must be a table")
        return True, None
    errors.extend(
        f"[hints]: unknown key {key!r} (allowed: enabled, steps)"
        for key in table
        if key not in ("enabled", "steps")
    )
    enabled = table.get("enabled", True)
    if not isinstance(enabled, bool):
        errors.append("[hints] enabled must be true or false")
        enabled = True
    steps: tuple[str, ...] | None = None
    if "steps" in table:
        raw = table["steps"]
        if not isinstance(raw, list) or not all(isinstance(v, str) for v in raw):
            errors.append("[hints] steps must be a list of step names")
        else:
            errors.extend(
                f"[hints] steps: unknown step {name!r} (valid: {', '.join(STEPS)})"
                for name in raw
                if name not in STEPS
            )
            steps = tuple(raw)
    return enabled, steps


def _parse_models_table(table: Any, errors: list[str]) -> bool:
    if not isinstance(table, dict):
        errors.append("[models] must be a table")
        return False
    errors.extend(
        f"[models]: unknown key {key!r} (allowed: offline)" for key in table if key != "offline"
    )
    offline = table.get("offline", False)
    if not isinstance(offline, bool):
        errors.append("[models] offline must be true or false")
        return False
    return offline


def _parse_skin_table(table: Any, errors: list[str]) -> SkinSettings:
    """The `[skin]` table: the thresholds of the skin guard."""
    if not isinstance(table, dict):
        errors.append("[skin] must be a table")
        return SkinSettings()
    values: dict[str, Any] = {}
    for key, value in table.items():
        if key == "correct":
            if not isinstance(value, bool):
                errors.append("[skin] correct must be true or false")
            else:
                values[key] = value
            continue
        if key not in SKIN_KEYS:
            errors.append(
                f"[skin]: unknown key {key!r} (allowed: {', '.join(sorted(SKIN_KEYS))}, correct)"
            )
            continue
        low, high = SKIN_KEYS[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or is_nan(value)
            or not low <= value <= high
        ):
            errors.append(f"[skin] {key} must be a number from {low:g} to {high:g}")
            continue
        values[key] = float(value)
    settings = replace(SkinSettings(), **values)
    if settings.hue_min >= settings.hue_max:
        errors.append("[skin] hue_min must be smaller than hue_max")
    return settings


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
                tool = registry.get(step, name)
                if step == "deliver" and is_judge(tool):
                    errors.append(f"judge {name!r} cannot be used in step 'deliver'")
                used.setdefault(name, []).append(tool)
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
        results = [(tool, tool.validate_options(table)) for tool in used[name]]
        # a table shared by tools of the same name: a key is fine if any of them accepts it
        accepted = {
            key for key in table if any(not _is_unknown(key, messages) for _, messages in results)
        }
        seen: set[str] = set()
        for _, messages in results:
            for message in messages:
                skip = any(
                    key in accepted and message.startswith(f"unknown option {key!r}")
                    for key in table
                )
                if not skip and message not in seen:
                    seen.add(message)
                    errors.append(f"[options.{name}]: {message}")
    return errors


def _is_unknown(key: str, messages: list[str]) -> bool:
    return any(m.startswith(f"unknown option {key!r}") for m in messages)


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
            if is_import_tool(tool) or is_judge(tool):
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

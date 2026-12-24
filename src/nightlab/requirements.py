"""Checks of the Python packages, Pillow features, programs and models that tools declare."""

import importlib.util
import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from PIL import features

from nightlab.config import PipelineConfig
from nightlab.models import ModelSpec, is_cached, is_offline
from nightlab.registry import Registry
from nightlab.steps import STEPS
from nightlab.tools.external import version_problem

_find_spec = importlib.util.find_spec

#: Python packages that ship in an optional extra.
EXTRA_FOR_PACKAGE: Mapping[str, str] = {"onnxruntime": "ai"}


@dataclass
class Requirements:
    """Result of checking the tools used by a config."""

    errors: list[str] = field(default_factory=list)
    #: models to download before the run (never populated in offline mode)
    missing_models: list[ModelSpec] = field(default_factory=list)


def check_requirements(
    config: PipelineConfig, registry: Registry, catalogue: Mapping[str, ModelSpec]
) -> Requirements:
    """Check everything the configured tools declare they need; nothing is changed."""
    result = Requirements()
    offline = is_offline(config.offline)
    seen_models: set[str] = set()
    for tool in used_tools(config, registry):
        for package in _declared(tool, config, "packages", result.errors):
            if not _package_available(package):
                result.errors.append(_package_message(tool.name, package))
        for feature in _declared(tool, config, "pillow_features", result.errors):
            if not features.check(feature):
                result.errors.append(_pillow_feature_message(tool.name, feature))
        for program in _declared(tool, config, "programs", result.errors):
            if shutil.which(program) is None:
                result.errors.append(
                    f"tool {tool.name!r} needs the program {program!r}, which is not on PATH"
                )
            elif (problem := version_problem(program)) is not None:
                result.errors.append(f"tool {tool.name!r}: {problem}")
        for model_name in _declared(tool, config, "models", result.errors):
            _check_model(tool.name, model_name, catalogue, offline, seen_models, result)
    return result


def _declared(tool: Any, config: PipelineConfig, kind: str, errors: list[str]) -> tuple[str, ...]:
    """What a tool needs of one kind (`packages`, `programs`, `models`).

    The static `requires_<kind>` attribute always applies. A tool may also define
    `requirements_for(options)`, returning a mapping with the same keys, for needs that
    depend on its options (for example a program that is only used by one setting), and
    `requirements_for_config(config)` for needs that depend on the whole configuration.
    `requires_pillow_features` (names for `PIL.features.check`) is internal, used by the
    built-in `avif` tool; it is not part of the plugin API.
    """
    needed = list(getattr(tool, f"requires_{kind}", ()))
    from_config = getattr(tool, "requirements_for_config", None)
    if from_config is not None:
        try:
            needed.extend(n for n in _names(from_config(config), kind) if n not in needed)
        except Exception as exc:  # a plugin bug is a configuration problem, not a crash
            message = f"tool {tool.name!r}: requirements_for_config() failed: {exc}"
            if message not in errors:
                errors.append(message)
    dynamic = getattr(tool, "requirements_for", None)
    if dynamic is not None:
        options = config.options.get(tool.name, {})
        try:
            extra = dynamic(options if isinstance(options, dict) else {})
            needed.extend(name for name in _names(extra, kind) if name not in needed)
        except Exception as exc:  # a plugin bug is a configuration problem, not a crash
            message = f"tool {tool.name!r}: requirements_for() failed: {exc}"
            if message not in errors:
                errors.append(message)
    return tuple(needed)


def _names(declared: Mapping[str, Any], kind: str) -> tuple[str, ...]:
    """The names a requirements hook returned for `kind`. A bare string is refused: it would
    be read letter by letter, one requirement per character."""
    names = declared.get(kind, ())
    if isinstance(names, str):
        raise TypeError(f"{kind!r} must be a list or tuple of names, not the string {names!r}")
    return tuple(names)


def required_models(
    config: PipelineConfig, registry: Registry, catalogue: Mapping[str, ModelSpec]
) -> tuple[list[ModelSpec], list[str]]:
    """All catalogue models the configured tools declare (cached or not), and error messages
    for names missing from the catalogue."""
    specs: dict[str, ModelSpec] = {}
    errors: list[str] = []
    for tool in used_tools(config, registry):
        for model_name in _declared(tool, config, "models", errors):
            spec = catalogue.get(model_name)
            if spec is None:
                errors.append(_unknown_model_message(tool.name, model_name, catalogue))
            else:
                specs.setdefault(model_name, spec)
    return list(specs.values()), errors


def _unknown_model_message(
    tool_name: str, model_name: str, catalogue: Mapping[str, ModelSpec]
) -> str:
    known = ", ".join(sorted(catalogue)) or "none"
    return (
        f"tool {tool_name!r} needs the model {model_name!r}, which is not in the catalogue "
        f"(known: {known})"
    )


def used_tools(config: PipelineConfig, registry: Registry) -> list[Any]:
    tools: list[Any] = []
    seen: set[int] = set()
    for step in STEPS:
        for name in config.steps[step].tools:
            if not registry.has(step, name):
                continue
            tool = registry.get(step, name)
            if id(tool) not in seen:
                seen.add(id(tool))
                tools.append(tool)
    return tools


def _package_available(package: str) -> bool:
    try:
        return _find_spec(package) is not None
    except (ImportError, ValueError):
        return False


def _package_message(tool_name: str, package: str) -> str:
    extra = EXTRA_FOR_PACKAGE.get(package)
    if extra is None:
        return (
            f"tool {tool_name!r} needs the Python package {package!r}; "
            f"install it with: pip install {package}"
        )
    return (
        f"tool {tool_name!r} needs the Python package {package!r} (extra {extra!r}); install it "
        f'with: uv sync --extra {extra}   or: pip install "nightlab[{extra}]"'
    )


def _pillow_feature_message(tool_name: str, feature: str) -> str:
    return (
        f"tool {tool_name!r} needs a Pillow build with {feature.upper()} support, and this "
        f'Pillow has none; check with: {sys.executable} -c "from PIL import features; '
        f"print(features.check('{feature}'))\" (it must print True)"
    )


def _check_model(
    tool_name: str,
    model_name: str,
    catalogue: Mapping[str, ModelSpec],
    offline: bool,
    seen: set[str],
    result: Requirements,
) -> None:
    spec = catalogue.get(model_name)
    if spec is None:
        result.errors.append(_unknown_model_message(tool_name, model_name, catalogue))
        return
    if model_name in seen or is_cached(spec):
        return
    if offline:
        result.errors.append(
            f"tool {tool_name!r} needs the model {model_name!r}, which is not downloaded and "
            f"offline mode is on; run: nightlab models download {model_name}"
        )
        seen.add(model_name)
        return
    seen.add(model_name)
    result.missing_models.append(spec)

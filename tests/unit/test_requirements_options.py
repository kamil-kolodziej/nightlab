"""Requirements that depend on a tool's options (`requirements_for`)."""

from collections.abc import Mapping
from typing import Any

import pytest

from nightlab.config import parse_config
from nightlab.registry import Registry
from nightlab.requirements import check_requirements, required_models
from tests.fakes import _Base
from tests.unit.test_requirements import CATALOGUE


class Optional(_Base):
    name = "optional"
    steps = frozenset({"local"})
    allowed_options = frozenset({"mode"})
    requires_programs = ("nightlab-static-prog",)

    def requirements_for(self, options: Mapping[str, Any]) -> Mapping[str, tuple[str, ...]]:
        if options.get("mode") == "heavy":
            return {"programs": ("nightlab-heavy-prog",), "models": ("tiny-model",)}
        return {}


REGISTRY = Registry([Optional])


@pytest.fixture(autouse=True)
def empty_path(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NIGHTLAB_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))


def config(options: dict[str, Any] | None = None) -> Any:
    data: dict[str, Any] = {"steps": {"import": "link", "local": "optional"}}
    if options is not None:
        data["options"] = {"optional": options}
    return parse_config(data)


def test_static_requirements_always_apply() -> None:
    errors = check_requirements(config(), REGISTRY, CATALOGUE).errors
    assert len(errors) == 1 and "nightlab-static-prog" in errors[0]


def test_option_dependent_requirements_are_added() -> None:
    result = check_requirements(config({"mode": "heavy"}), REGISTRY, CATALOGUE)
    text = " ".join(result.errors)
    assert "nightlab-static-prog" in text and "nightlab-heavy-prog" in text
    assert [m.name for m in result.missing_models] == ["tiny-model"]


def test_required_models_include_option_dependent_ones() -> None:
    specs, errors = required_models(config({"mode": "heavy"}), REGISTRY, CATALOGUE)
    assert [s.name for s in specs] == ["tiny-model"] and errors == []
    assert required_models(config(), REGISTRY, CATALOGUE) == ([], [])


class Exploding(_Base):
    name = "exploding"
    steps = frozenset({"local"})
    requires_programs = ("nightlab-static-prog",)

    def requirements_for(self, options: Mapping[str, Any]) -> Mapping[str, tuple[str, ...]]:
        raise RuntimeError("plugin bug")


def test_a_failing_requirements_hook_is_a_clean_error() -> None:
    data = {"steps": {"import": "link", "local": "exploding"}}
    registry = Registry([Exploding])
    result = check_requirements(parse_config(data), registry, CATALOGUE)
    texts = " ".join(result.errors)
    assert "requirements_for" in texts and "plugin bug" in texts and "exploding" in texts
    assert "nightlab-static-prog" in texts  # the static needs are still checked
    specs, errors = required_models(parse_config(data), registry, CATALOGUE)
    assert specs == [] and any("plugin bug" in e for e in errors)


class StringFromOptions(_Base):
    name = "stringy"
    steps = frozenset({"local"})

    def requirements_for(self, options: Mapping[str, Any]) -> Mapping[str, Any]:
        return {"programs": "nightlab-heavy-prog"}  # a plugin bug: not a tuple


class StringFromConfig(_Base):
    name = "stringy"
    steps = frozenset({"local"})

    def requirements_for_config(self, config: Any) -> Mapping[str, Any]:
        return {"programs": "nightlab-heavy-prog"}


@pytest.mark.parametrize(
    ("tool", "hook"),
    [(StringFromOptions, "requirements_for()"), (StringFromConfig, "requirements_for_config()")],
)
def test_a_string_instead_of_a_list_is_one_clear_error(tool: type, hook: str) -> None:
    data = {"steps": {"import": "link", "local": "stringy"}}
    errors = check_requirements(parse_config(data), Registry([tool]), CATALOGUE).errors
    assert len(errors) == 1, errors
    assert hook in errors[0] and "'stringy'" in errors[0] and "nightlab-heavy-prog" in errors[0]
    assert "needs the program 'n'" not in " ".join(errors)

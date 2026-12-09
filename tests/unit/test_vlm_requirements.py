"""What tools that use the VLM need: the llama-server program and the model pair."""

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from nightlab import models
from nightlab.config import parse_config
from nightlab.models import ModelSpec
from nightlab.registry import Registry
from nightlab.requirements import check_requirements, required_models
from nightlab.tools.vlm_base import VlmToolBase
from tests.fakes import _Base


class UsesVlm(VlmToolBase, _Base):
    name = "uses_vlm"
    steps = frozenset({"cull"})


def spec(name: str) -> ModelSpec:
    data = name.encode()
    return ModelSpec(
        name, f"https://models.example.org/{name}.gguf", hashlib.sha256(data).hexdigest(),
        len(data), "Apache-2.0", "https://example.org/l", "https://example.org",
    )  # fmt: skip


CATALOGUE: Mapping[str, ModelSpec] = {
    "qwen3-vl-8b-q4km": spec("qwen3-vl-8b-q4km"),
    "qwen3-vl-8b-mmproj-f16": spec("qwen3-vl-8b-mmproj-f16"),
}
REGISTRY = Registry([UsesVlm])


def config(**extra: Any):  # type: ignore[no-untyped-def]
    return parse_config({"steps": {"import": "link", "cull": "uses_vlm"}, **extra})


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NIGHTLAB_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))


def test_a_vlm_tool_needs_llama_server_and_both_models() -> None:
    result = check_requirements(config(), REGISTRY, CATALOGUE)
    assert any("llama-server" in e for e in result.errors)
    assert {m.name for m in result.missing_models} == {
        "qwen3-vl-8b-q4km",
        "qwen3-vl-8b-mmproj-f16",
    }


def test_offline_mode_reports_the_missing_models() -> None:
    result = check_requirements(config(models={"offline": True}), REGISTRY, CATALOGUE)
    assert sum("offline mode is on" in e for e in result.errors) == 2


def test_an_external_endpoint_needs_neither_program_nor_models() -> None:
    result = check_requirements(
        config(vlm={"endpoint": "http://127.0.0.1:8080"}), REGISTRY, CATALOGUE
    )
    assert result.errors == [] and result.missing_models == []


def test_required_models_lists_the_pair_for_downloads() -> None:
    specs, problems = required_models(config(), REGISTRY, CATALOGUE)
    assert problems == [] and {s.name for s in specs} == set(CATALOGUE)
    assert (
        required_models(config(vlm={"endpoint": "http://localhost:1"}), REGISTRY, CATALOGUE)[0]
        == []
    )


def test_cached_models_are_not_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(models, "is_cached", lambda s: True)
    monkeypatch.setattr("nightlab.requirements.is_cached", lambda s: True)
    result = check_requirements(config(), REGISTRY, CATALOGUE)
    assert result.missing_models == []

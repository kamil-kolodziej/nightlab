"""Checks of the packages, programs and models that tools declare."""

import hashlib
import os
import stat
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from nightlab.config import PipelineConfig, parse_config
from nightlab.models import ModelSpec, model_path
from nightlab.registry import Registry
from nightlab.requirements import check_requirements
from nightlab.tools.export_web import AvifExport
from tests.fakes import _Base

PAYLOAD = b"model-bytes"


def spec_for(name: str = "tiny-model") -> ModelSpec:
    return ModelSpec(
        name=name,
        url=f"https://models.example.org/{name}.onnx",
        sha256=hashlib.sha256(PAYLOAD).hexdigest(),
        size=len(PAYLOAD),
        license="MIT",
        license_url="https://example.org/license",
        source="https://example.org/project",
    )


class NeedsPackage(_Base):
    name = "needs_package"
    steps = frozenset({"local"})
    requires_packages = ("fake_pkg_for_tests",)


class NeedsOnnx(_Base):
    name = "needs_onnx"
    steps = frozenset({"local"})
    requires_packages = ("onnxruntime",)


class NeedsProgram(_Base):
    name = "needs_program"
    steps = frozenset({"local"})
    requires_programs = ("nightlab-fake-prog",)


class NeedsModel(_Base):
    name = "needs_model"
    steps = frozenset({"local"})
    requires_models = ("tiny-model",)


class NeedsUnknownModel(_Base):
    name = "needs_unknown_model"
    steps = frozenset({"local"})
    requires_models = ("no-such-model",)


class Unused(_Base):
    name = "unused"
    steps = frozenset({"style"})
    requires_packages = ("another_missing_package",)
    requires_programs = ("another-missing-program",)
    requires_models = ("tiny-model",)


REGISTRY = Registry([NeedsPackage, NeedsOnnx, NeedsProgram, NeedsModel, NeedsUnknownModel, Unused])
CATALOGUE: Mapping[str, ModelSpec] = {"tiny-model": spec_for()}


def config_with(local: Any, **extra: Any) -> PipelineConfig:
    return parse_config({"steps": {"import": "link", "local": local}, **extra})


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NIGHTLAB_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("NIGHTLAB_OFFLINE", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))


def test_missing_package_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nightlab.requirements._find_spec", lambda name: None)
    result = check_requirements(config_with("needs_onnx"), REGISTRY, CATALOGUE)
    assert len(result.errors) == 1
    message = result.errors[0]
    assert "onnxruntime" in message and "needs_onnx" in message
    assert "uv sync --extra ai" in message and 'pip install "nightlab[ai]"' in message


def test_missing_package_without_known_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nightlab.requirements._find_spec", lambda name: None)
    result = check_requirements(config_with("needs_package"), REGISTRY, CATALOGUE)
    assert "fake_pkg_for_tests" in result.errors[0]
    assert "pip install fake_pkg_for_tests" in result.errors[0]


def test_present_package_is_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_find_spec(name: str) -> object:
        seen.append(name)
        return object()

    monkeypatch.setattr("nightlab.requirements._find_spec", fake_find_spec)
    result = check_requirements(config_with("needs_onnx"), REGISTRY, CATALOGUE)
    assert result.errors == [] and seen == ["onnxruntime"]


def test_missing_program_is_an_error() -> None:
    result = check_requirements(config_with("needs_program"), REGISTRY, CATALOGUE)
    assert len(result.errors) == 1
    assert "nightlab-fake-prog" in result.errors[0] and "needs_program" in result.errors[0]


def test_present_program_is_ok(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "nightlab-fake-prog"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    assert check_requirements(config_with("needs_program"), REGISTRY, CATALOGUE).errors == []


def test_missing_model_is_reported_for_download() -> None:
    result = check_requirements(config_with("needs_model"), REGISTRY, CATALOGUE)
    assert result.errors == []
    assert [m.name for m in result.missing_models] == ["tiny-model"]


def test_cached_model_is_not_missing() -> None:
    path = model_path(CATALOGUE["tiny-model"])
    path.parent.mkdir(parents=True)
    path.write_bytes(PAYLOAD)
    result = check_requirements(config_with("needs_model"), REGISTRY, CATALOGUE)
    assert result.errors == [] and result.missing_models == []


def test_corrupted_cached_model_counts_as_missing() -> None:
    path = model_path(CATALOGUE["tiny-model"])
    path.parent.mkdir(parents=True)
    path.write_bytes(b"corrupted")
    result = check_requirements(config_with("needs_model"), REGISTRY, CATALOGUE)
    assert [m.name for m in result.missing_models] == ["tiny-model"]


def test_missing_model_offline_by_config() -> None:
    config = config_with("needs_model", models={"offline": True})
    result = check_requirements(config, REGISTRY, CATALOGUE)
    assert result.missing_models == []
    assert len(result.errors) == 1
    assert "nightlab models download tiny-model" in result.errors[0]
    assert "offline" in result.errors[0]


def test_missing_model_offline_by_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NIGHTLAB_OFFLINE", "1")
    result = check_requirements(config_with("needs_model"), REGISTRY, CATALOGUE)
    assert "nightlab models download tiny-model" in result.errors[0]


def test_environment_zero_does_not_force_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NIGHTLAB_OFFLINE", "0")
    result = check_requirements(config_with("needs_model"), REGISTRY, CATALOGUE)
    assert result.errors == [] and len(result.missing_models) == 1


def test_unknown_model_name_is_an_error() -> None:
    result = check_requirements(config_with("needs_unknown_model"), REGISTRY, CATALOGUE)
    assert "no-such-model" in result.errors[0]


def test_only_tools_used_in_the_config_are_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nightlab.requirements._find_spec", lambda name: None)
    result = check_requirements(config_with("none"), REGISTRY, CATALOGUE)
    assert result.errors == [] and result.missing_models == []


def test_missing_model_listed_once_for_several_tools() -> None:
    config = config_with(["needs_model", "needs_model"])
    result = check_requirements(config, REGISTRY, CATALOGUE)
    assert len(result.missing_models) == 1


def avif_config() -> PipelineConfig:
    return parse_config({"steps": {"import": "link", "export": "avif", "deliver": "copy"}})


def test_avif_without_pillow_support_fails_before_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("PIL.features.check", lambda name: False)
    result = check_requirements(avif_config(), Registry([AvifExport]), CATALOGUE)
    assert len(result.errors) == 1
    message = result.errors[0]
    assert "'avif'" in message and "AVIF" in message
    assert "features.check('avif')" in message
    assert f"{sys.executable} -c" in message  # the Python that runs nightlab


def test_avif_with_pillow_support_passes_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    def supported(name: str) -> bool:
        asked.append(name)
        return True

    monkeypatch.setattr("PIL.features.check", supported)
    result = check_requirements(avif_config(), Registry([AvifExport]), CATALOGUE)
    assert result.errors == [] and asked == ["avif"]

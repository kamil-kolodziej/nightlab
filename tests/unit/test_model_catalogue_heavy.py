"""The heavy-path entries of the built-in catalogue are complete and pinned."""

import re

import pytest

from nightlab.models import BUILTIN_MODELS, load_catalogue, require_model

HEAVY = {
    "qwen3-vl-8b-q4km",
    "qwen3-vl-8b-mmproj-f16",
    "rawdenoise-nind",
    "rawdenoise-okeinla",
    "denoise-nafnet",
    "sam21-small",
}
ARCHIVES = {"rawdenoise-nind", "rawdenoise-okeinla", "denoise-nafnet", "sam21-small"}


def heavy_specs():  # type: ignore[no-untyped-def]
    return [spec for spec in BUILTIN_MODELS if spec.name in HEAVY]


def test_all_heavy_entries_exist() -> None:
    assert {spec.name for spec in heavy_specs()} == HEAVY
    assert set(load_catalogue()) >= HEAVY


@pytest.mark.parametrize("spec", heavy_specs(), ids=lambda s: s.name)
def test_entries_are_pinned(spec) -> None:  # type: ignore[no-untyped-def]
    assert re.fullmatch(r"[0-9a-f]{64}", spec.sha256)
    assert spec.size > 1_000_000
    assert spec.license.strip() and spec.license_url.startswith("https://")
    assert spec.source.startswith("https://")
    assert spec.url.startswith("https://")
    assert "/main/" not in spec.url and "/master/" not in spec.url and "latest" not in spec.url


@pytest.mark.parametrize("spec", heavy_specs(), ids=lambda s: s.name)
def test_archive_entries_pin_every_member(spec) -> None:  # type: ignore[no-untyped-def]
    if spec.name in ARCHIVES:
        assert spec.url.endswith(".dtmodel")
        assert spec.members
        for member in spec.members:
            assert re.fullmatch(r"[0-9a-f]{64}", member.sha256)
            assert member.path.endswith(".onnx") and member.size > 1_000_000
    else:
        assert not spec.members and spec.url.endswith(".gguf")
        assert re.search(r"[0-9a-f]{40}", spec.url)  # fixed revision


def test_member_files_used_by_the_tools() -> None:
    catalogue = load_catalogue()
    names = lambda n: {m.filename for m in catalogue[n].members}  # noqa: E731
    assert names("rawdenoise-nind") == {"model_bayer.onnx", "model_linear.onnx"}
    assert names("rawdenoise-okeinla") == {"model_bayer.onnx"}
    assert names("denoise-nafnet") == {"model.onnx"}
    assert names("sam21-small") == {"encoder.onnx", "decoder.onnx"}


def test_licences_are_recorded() -> None:
    catalogue = load_catalogue()
    assert "Apache-2.0" in catalogue["qwen3-vl-8b-q4km"].license
    assert "GPL-3.0" in catalogue["rawdenoise-nind"].license
    assert "GPL-3.0" in catalogue["rawdenoise-okeinla"].license
    assert "MIT" in catalogue["denoise-nafnet"].license
    assert "Apache-2.0" in catalogue["sam21-small"].license


def test_require_model_returns_a_member(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from nightlab import models

    spec = load_catalogue()["sam21-small"]
    monkeypatch.setattr(models, "is_cached", lambda s: True)
    path = require_model("sam21-small", "decoder.onnx")
    assert path.name == "decoder.onnx" and path.parent.name == "sam21-small"
    assert require_model("sam21-small").name == spec.members[0].filename

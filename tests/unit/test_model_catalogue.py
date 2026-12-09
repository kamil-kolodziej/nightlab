"""The built-in model catalogue."""

import re

import pytest

from nightlab import models
from nightlab.models import BUILTIN_MODELS, load_catalogue, require_model

EXPECTED = {
    "yunet",
    "face-landmarks",
    "face-blendshapes",
    "segformer-b0-ade",
    "nima-mobilenet",
}


def test_builtin_names() -> None:
    assert {spec.name for spec in BUILTIN_MODELS} >= EXPECTED
    assert len({spec.name for spec in BUILTIN_MODELS}) == len(BUILTIN_MODELS)


@pytest.mark.parametrize(
    "spec",
    [s for s in BUILTIN_MODELS if not s.members and s.url.endswith(".onnx")],
    ids=lambda s: s.name,
)
def test_entries_are_complete_and_pinned(spec: models.ModelSpec) -> None:
    assert spec.url.startswith("https://") and spec.url.endswith(".onnx")
    assert re.fullmatch(r"[0-9a-f]{64}", spec.sha256)
    assert 0 < spec.size <= 100 * 1024 * 1024
    assert spec.license.strip() and spec.license_url.startswith("https://")
    assert spec.source.startswith("https://")
    # URLs point at a fixed revision, not at a moving branch
    assert "/main/" not in spec.url and "/master/" not in spec.url
    assert re.search(r"[0-9a-f]{40}", spec.url)


def test_catalogue_contains_builtins() -> None:
    assert set(load_catalogue()) >= EXPECTED


def test_require_model_returns_the_cached_file(
    tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b"fake-model"
    import hashlib

    spec = models.ModelSpec(
        "tiny", "https://example.org/a/tiny.onnx", hashlib.sha256(data).hexdigest(),
        len(data), "MIT", "https://example.org/l", "https://example.org",
    )  # fmt: skip
    monkeypatch.setattr(models, "BUILTIN_MODELS", (spec,))
    monkeypatch.setenv("NIGHTLAB_MODELS_DIR", str(tmp_path))
    with pytest.raises(models.ModelError, match="nightlab models download tiny"):
        require_model("tiny")
    path = models.model_path(spec)
    path.parent.mkdir(parents=True)
    path.write_bytes(data)
    assert require_model("tiny") == path


def test_require_unknown_model_is_an_error() -> None:
    with pytest.raises(models.ModelError, match="unknown model"):
        require_model("no-such-model")

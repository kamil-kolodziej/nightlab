"""The shipped configurations are valid for the installed tools."""

from pathlib import Path

import pytest

from nightlab.config import default_config_path, load_config, validate
from nightlab.models import load_catalogue
from nightlab.registry import Registry
from nightlab.requirements import required_models

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = Registry.from_entry_points()


def test_default_config_is_light() -> None:
    config = load_config(default_config_path())
    validate(config, REGISTRY)
    assert config.options["basic"]["denoise"] == "nlm"
    used = {name for spec in config.steps.values() for name in spec.tools}
    assert not {name for name in used if name.startswith("vlm_")}
    specs, problems = required_models(config, REGISTRY, load_catalogue())
    assert problems == [] and not any(s.size > 100_000_000 for s in specs)


def test_the_vlm_example_is_valid_and_uses_the_heavy_path() -> None:
    path = ROOT / "examples" / "pipeline-vlm.toml"
    config = load_config(path)
    assert validate(config, REGISTRY) == []
    assert config.steps["develop"].tools == ("basic", "vlm_edit")
    assert config.options["basic"]["denoise"] == "okeinla"
    specs, problems = required_models(config, REGISTRY, load_catalogue())
    assert problems == []
    assert {s.name for s in specs} >= {
        "qwen3-vl-8b-q4km",
        "qwen3-vl-8b-mmproj-f16",
        "rawdenoise-okeinla",
        "sam21-small",
    }


@pytest.mark.parametrize("path", sorted((ROOT / "examples").glob("*.toml")), ids=lambda p: p.name)
def test_every_example_has_no_personal_paths(path: Path) -> None:
    text = path.read_text()
    assert "/home/" not in text and "/Users/" not in text

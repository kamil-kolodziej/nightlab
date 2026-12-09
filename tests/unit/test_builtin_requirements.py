"""What every built-in tool declares it needs (packages, programs, models)."""

from typing import Any

import pytest

from nightlab.models import BUILTIN_MODELS
from nightlab.registry import Registry

REGISTRY = Registry.from_entry_points()

#: (step, tool) -> (packages, programs, models) that always apply
STATIC: dict[tuple[str, str], tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    ("cull", "eyes"): (
        ("onnxruntime",),
        (),
        ("yunet", "face-landmarks", "face-blendshapes"),
    ),
    ("cull", "aesthetic"): (("onnxruntime",), (), ("nima-mobilenet",)),
    ("local", "face_light"): ((), (), ("yunet",)),
    ("local", "sky"): (("onnxruntime",), (), ("segformer-b0-ade",)),
    ("develop", "darktable"): ((), ("darktable-cli",), ()),
}

#: tools whose needs depend on their options: (step, tool, options) -> expected extra needs
DYNAMIC: list[tuple[str, str, dict[str, Any], dict[str, tuple[str, ...]]]] = [
    ("develop", "basic", {}, {"packages": ("lensfunpy",)}),
    ("develop", "basic", {"lens_correction": False}, {}),
    ("cull", "blur", {}, {}),
    ("cull", "blur", {"use_faces": "yes"}, {"models": ("yunet",)}),
    ("export", "jpeg", {"metadata": "exiftool"}, {"programs": ("exiftool",)}),
    ("export", "webp", {"metadata": "exiftool"}, {"programs": ("exiftool",)}),
    ("export", "avif", {"metadata": "exiftool"}, {"programs": ("exiftool",)}),
    ("export", "jpeg", {}, {}),
]


@pytest.mark.parametrize(("key", "expected"), STATIC.items(), ids=lambda v: str(v)[:40])
def test_static_requirements(
    key: tuple[str, str], expected: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]
) -> None:
    tool = REGISTRY.get(*key)
    assert tuple(getattr(tool, "requires_packages", ())) == expected[0]
    assert tuple(getattr(tool, "requires_programs", ())) == expected[1]
    assert tuple(getattr(tool, "requires_models", ())) == expected[2]


@pytest.mark.parametrize(("step", "name", "options", "expected"), DYNAMIC)
def test_option_dependent_requirements(
    step: str, name: str, options: dict[str, Any], expected: dict[str, tuple[str, ...]]
) -> None:
    tool = REGISTRY.get(step, name)
    assert dict(tool.requirements_for(options)) == expected


def test_tools_without_needs_declare_none() -> None:
    plain = [
        ("cull", "exposure"),
        ("cull", "duplicates"),
        ("cull", "series"),
        ("local", "clahe"),
        ("style", "lut"),
        ("crop", "level"),
        ("import", "link"),
        ("import", "copy"),
        ("deliver", "copy"),
    ]
    for step, name in plain:
        tool = REGISTRY.get(step, name)
        for attribute in ("requires_packages", "requires_programs", "requires_models"):
            assert not getattr(tool, attribute, ()), (name, attribute)


def test_every_declared_model_is_in_the_catalogue() -> None:
    catalogue = {spec.name for spec in BUILTIN_MODELS}
    for info in REGISTRY.all():
        tool = REGISTRY.get(info.steps[0], info.name)
        for model in getattr(tool, "requires_models", ()):
            assert model in catalogue, (info.name, model)
    for key in STATIC:
        assert set(getattr(REGISTRY.get(*key), "requires_models", ())) <= catalogue


def test_every_catalogue_model_is_used_by_a_tool() -> None:
    """Models are needed statically, by an option, or by the `[vlm]` configuration."""
    from nightlab.config import parse_config

    used = {"yunet"}  # also used (optionally) by the blur judge
    variants: list[dict[str, Any]] = [
        {},
        {"mask": "sam"},
        {"faces": "sam"},
        {"denoise": "nind"},
        {"denoise": "okeinla"},
    ]
    config = parse_config({"steps": {"import": "copy"}})
    for info in REGISTRY.all():
        tool = REGISTRY.get(info.steps[0], info.name)
        used.update(getattr(tool, "requires_models", ()))
        for options in variants:
            used.update(getattr(tool, "requirements_for", lambda o: {})(options).get("models", ()))
        if hasattr(tool, "requirements_for_config"):
            used.update(tool.requirements_for_config(config).get("models", ()))
    assert {spec.name for spec in BUILTIN_MODELS} <= used


def test_model_driven_tools_declare_the_server_and_the_models() -> None:
    from nightlab.config import parse_config

    config = parse_config({"steps": {"import": "copy"}})
    external = parse_config(
        {"steps": {"import": "copy"}, "vlm": {"endpoint": "http://127.0.0.1:1"}}
    )
    for key in (("cull", "vlm_judge"), ("cull", "vlm_series"), ("develop", "vlm_edit"),
                ("local", "vlm_local"), ("crop", "vlm_crop")):  # fmt: skip
        tool = REGISTRY.get(*key)
        needs = tool.requirements_for_config(config)
        assert needs["programs"] == ("llama-server",)
        assert needs["models"] == ("qwen3-vl-8b-q4km", "qwen3-vl-8b-mmproj-f16")
        assert tool.requirements_for_config(external) == {}

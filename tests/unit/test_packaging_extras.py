"""Optional dependency groups declared in pyproject.toml."""

import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def project() -> dict[str, object]:
    with PYPROJECT.open("rb") as handle:
        data: dict[str, object] = tomllib.load(handle)["project"]
    return data


def test_ai_extra_has_onnxruntime_only() -> None:
    extras = project()["optional-dependencies"]
    assert isinstance(extras, dict)
    names = [str(dep).split(">")[0].split("=")[0].strip() for dep in extras["ai"]]
    assert names == ["onnxruntime"]


def test_opencv_variants_cannot_clash() -> None:
    everything = " ".join(str(d) for d in project()["dependencies"])  # type: ignore[attr-defined]
    for extra in project()["optional-dependencies"].values():  # type: ignore[attr-defined]
        everything += " " + " ".join(extra)
    assert "mediapipe" not in everything and "opencv-contrib" not in everything
    assert "opencv-python-headless" in everything

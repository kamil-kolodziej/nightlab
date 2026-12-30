"""`basic` develop tool: the lens correction option."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab.tools import develop_basic
from nightlab.tools.develop_basic import BasicDevelop
from nightlab.tools.imageio import read_image
from tests.conftest import make_source_jpeg
from tests.lens_fakes import FakeModifier, distort, install_lensfun
from tests.sony_fakes import write_sony_raw


def straight_scene() -> Any:
    image = np.full((60, 80, 3), 0.25, dtype=np.float32)
    image[::10, :] = 0.02
    image[:, ::10] = 0.02
    return image


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.setattr(develop_basic, "decode_raw", lambda path: distort(straight_scene()))
    raw = tmp_path / "A.ARW"
    raw.write_bytes(b"x")
    source = make_source_jpeg(tmp_path / "A.JPG", iso=100)  # make TESTCAM, lens "Test Lens 50mm"
    return raw, source


def develop(raw: Path, source: Path, tmp_path: Path, ctx_factory: Any, **options: Any) -> Any:
    ctx = ctx_factory(options, [source], "raw")
    out = BasicDevelop().run(raw, tmp_path, ctx)
    return read_image(out).astype(np.float32) / 65535, ctx


def test_option_off_never_touches_lensfun(
    setup: tuple[Path, Path], tmp_path: Path, ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden() -> object:
        raise AssertionError("lensfun must not be loaded")

    monkeypatch.setattr("nightlab.tools.lens._lensfun", forbidden)
    _, ctx = develop(*setup, tmp_path, ctx_factory, lens_correction=False)
    assert ctx.hints == []
    assert ctx.applied["lens_correction"] is False
    assert "lens_correction_reason" not in ctx.applied
    assert "lens_profile" not in ctx.applied


def test_unknown_lens_adds_a_hint_and_keeps_going(
    setup: tuple[Path, Path], tmp_path: Path, ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_lensfun(monkeypatch, lenses=())
    _, ctx = develop(*setup, tmp_path, ctx_factory)
    assert ctx.hints and "not in lensfun database" in ctx.hints[0]
    assert ctx.applied["lens_correction"] is False
    assert ctx.applied["lens_correction_reason"] == ctx.hints[0]
    assert "lensfun database" in ctx.applied["lens_correction_reason"]
    assert "lens_profile" not in ctx.applied


def test_known_lens_is_corrected(
    setup: tuple[Path, Path], tmp_path: Path, ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain, _ = develop(*setup, tmp_path, ctx_factory, lens_correction=False)
    database = install_lensfun(monkeypatch, lenses=("Test Lens 50mm",))
    database.cameras = ("TC-1",)
    database.profile_names = {"Test Lens 50mm": "Testcorp Test Lens 50mm Mk II"}
    corrected, ctx = develop(*setup, tmp_path, ctx_factory, lens_correction=True)
    assert ctx.hints == [] and FakeModifier.instances
    assert not np.allclose(corrected, plain, atol=0.01)
    assert ctx.applied["lens_correction"] is True
    assert ctx.applied["lens_profile"] == "Testcorp Test Lens 50mm Mk II"
    assert "lens_correction_reason" not in ctx.applied


def test_unknown_lens_is_corrected_with_the_data_in_the_raw(
    setup: tuple[Path, Path], tmp_path: Path, ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, source = setup
    write_sony_raw(raw, [0, -2048])
    plain, _ = develop(raw, source, tmp_path, ctx_factory, lens_correction=False)
    database = install_lensfun(monkeypatch, lenses=())
    database.cameras = ("TC-1",)
    corrected, ctx = develop(raw, source, tmp_path, ctx_factory)
    assert ctx.hints == []
    assert not np.allclose(corrected, plain, atol=0.01)
    assert ctx.applied["lens_correction"] is True
    assert ctx.applied["lens_profile"] == (
        "Sony correction data in the RAW (distortion, chromatic aberration)"
    )
    assert "lens_correction_reason" not in ctx.applied


def test_option_validation() -> None:
    tool = BasicDevelop()
    assert tool.validate_options({"lens_correction": True}) == []
    assert tool.validate_options({"lens_correction": False}) == []
    assert tool.validate_options({"lens_correction": "yes"})


def test_requirements_follow_the_option() -> None:
    tool = BasicDevelop()
    assert tool.requirements_for({}) == {"packages": ("lensfunpy",)}
    assert tool.requirements_for({"lens_correction": False}) == {}


def test_vignetting_option_validation() -> None:
    tool = BasicDevelop()
    for good in (0, 0.0, 0.5, 1, 1.0):
        assert tool.validate_options({"vignetting": good}) == []
    for bad in (-0.1, 1.1, True, "0.5", None, float("nan")):
        assert tool.validate_options({"vignetting": bad}), bad


def test_vignetting_option_reaches_the_correction(
    setup: tuple[Path, Path], tmp_path: Path, ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[float] = []
    original = develop_basic.apply_lens_correction

    def spy(image: Any, meta: Any, vignetting: float = 1.0, **kwargs: Any) -> Any:
        seen.append(vignetting)
        return original(image, meta, vignetting=vignetting, **kwargs)

    monkeypatch.setattr(develop_basic, "apply_lens_correction", spy)
    database = install_lensfun(monkeypatch, lenses=("Test Lens 50mm",))
    database.cameras = ("TC-1",)
    develop(*setup, tmp_path, ctx_factory)
    develop(*setup, tmp_path, ctx_factory, vignetting=0.2)
    assert seen == [0.5, 0.2]

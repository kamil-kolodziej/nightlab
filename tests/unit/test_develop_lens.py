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


def with_lens(source: Path, lens: str) -> Path:
    """A copy of the source JPEG whose EXIF names another lens."""
    from PIL import ExifTags, Image

    copy = source.with_name(f"{source.stem}-{lens.replace(' ', '_')}.jpg")
    with Image.open(source) as img:
        exif = img.getexif()
        exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.LensModel] = lens
        img.save(copy, exif=exif)
    return copy


def test_option_off_never_touches_lensfun(
    setup: tuple[Path, Path], tmp_path: Path, ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden() -> object:
        raise AssertionError("lensfun must not be loaded")

    monkeypatch.setattr("nightlab.tools.lens._lensfun", forbidden)
    _, ctx = develop(*setup, tmp_path, ctx_factory, lens_correction=False)
    assert ctx.hints == []


def test_unknown_lens_adds_a_hint_and_keeps_going(
    setup: tuple[Path, Path], tmp_path: Path, ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_lensfun(monkeypatch, lenses=())
    _, ctx = develop(*setup, tmp_path, ctx_factory)
    assert ctx.hints and "not in lensfun database" in ctx.hints[0]


def test_the_report_says_that_no_correction_happened(
    setup: tuple[Path, Path], tmp_path: Path, ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report must not claim a correction that did not happen (#13)."""
    install_lensfun(monkeypatch, lenses=())
    _, ctx = develop(*setup, tmp_path, ctx_factory)
    assert ctx.applied["lens_correction"] is False
    assert "not in lensfun database" in ctx.applied["lens_correction_reason"]
    assert "lens_profile" not in ctx.applied


def test_the_report_names_the_profile_that_was_used(
    setup: tuple[Path, Path], tmp_path: Path, ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = install_lensfun(monkeypatch, lenses=("Test Lens 50mm",))
    database.cameras = ("TC-1",)
    _, ctx = develop(*setup, tmp_path, ctx_factory, lens_correction=True)
    assert ctx.applied["lens_correction"] is True
    assert ctx.applied["lens_profile"] == "Test Lens 50mm"


def test_the_report_says_that_the_correction_is_off(
    setup: tuple[Path, Path], tmp_path: Path, ctx_factory: Any
) -> None:
    _, ctx = develop(*setup, tmp_path, ctx_factory, lens_correction=False)
    assert ctx.applied["lens_correction"] is False


def test_known_lens_is_corrected(
    setup: tuple[Path, Path], tmp_path: Path, ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain, _ = develop(*setup, tmp_path, ctx_factory, lens_correction=False)
    database = install_lensfun(monkeypatch, lenses=("Test Lens 50mm",))
    database.cameras = ("TC-1",)
    corrected, ctx = develop(*setup, tmp_path, ctx_factory, lens_correction=True)
    assert ctx.hints == [] and FakeModifier.instances
    assert not np.allclose(corrected, plain, atol=0.01)


def test_option_validation() -> None:
    tool = BasicDevelop()
    assert tool.validate_options({"lens_correction": True}) == []
    assert tool.validate_options({"lens_correction": False}) == []
    assert tool.validate_options({"lens_correction": "yes"})


def test_the_lens_profiles_option_is_a_table_of_names() -> None:
    tool = BasicDevelop()
    good = {"E PZ 16-50mm F3.5-5.6 OSS II": "Sony E PZ 16-50mm F3.5-5.6 OSS"}
    assert tool.validate_options({"lens_profiles": good}) == []
    for bad in ({}, {"lens": 1}, {"lens": ""}, {"": "profile"}, [], "profile", 5):
        assert tool.validate_options({"lens_profiles": bad}), bad


def test_the_profile_named_in_the_configuration_is_used(
    setup: tuple[Path, Path], tmp_path: Path, ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = install_lensfun(monkeypatch, lenses=("Other Lens 35mm",))
    database.cameras = ("TC-1",)
    _, ctx = develop(
        *setup,
        tmp_path,
        ctx_factory,
        lens_profiles={"Test Lens 50mm": "Other Lens 35mm"},
    )
    assert ctx.applied["lens_profile"] == "Other Lens 35mm"
    assert "lens_profile_approximate" not in ctx.applied


def test_the_report_says_that_the_profile_of_a_close_model_was_used(
    setup: tuple[Path, Path], tmp_path: Path, ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The II of a lens that is only in the database as I: the report has to say so (#2)."""
    raw, source = setup
    database = install_lensfun(monkeypatch, lenses=("Test Lens 50mm",))
    database.cameras = ("TC-1",)
    _, ctx = develop(raw, with_lens(source, "Test Lens 50mm II"), tmp_path, ctx_factory)
    assert ctx.applied["lens_profile"] == "Test Lens 50mm"
    assert ctx.applied["lens_profile_approximate"] is True
    assert ctx.hints and "close model" in ctx.hints[0]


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

    def spy(image: Any, meta: Any, vignetting: float = 1.0, overrides: Any = None) -> Any:
        seen.append(vignetting)
        return original(image, meta, vignetting=vignetting, overrides=overrides)

    monkeypatch.setattr(develop_basic, "apply_lens_correction", spy)
    database = install_lensfun(monkeypatch, lenses=("Test Lens 50mm",))
    database.cameras = ("TC-1",)
    develop(*setup, tmp_path, ctx_factory)
    develop(*setup, tmp_path, ctx_factory, vignetting=0.2)
    assert seen == [0.5, 0.2]

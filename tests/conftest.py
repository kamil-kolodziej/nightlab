import functools
import logging
from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image
from PIL.TiffImagePlugin import IFDRational

from nightlab.tools.base import ToolContext
from nightlab.tools.imageio import write_tiff16
from tests.fake_programs import install_llama_server


def gradient_bgr(height: int = 48, width: int = 64, seed: int = 0) -> np.ndarray:  # type: ignore[type-arg]
    """Deterministic synthetic float32 BGR image in [0, 1] with structure and some noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    base = np.stack([x / width, y / height, (x + y) / (width + height)], axis=-1)
    noise = rng.normal(0, 0.03, base.shape).astype(np.float32)
    return np.clip(base * 0.8 + 0.1 + noise, 0, 1).astype(np.float32)


def make_source_jpeg(
    path: Path,
    orientation: int = 6,
    iso: int | None = 1600,
    size: tuple[int, int] = (64, 48),
    rich: bool = False,
    icc: bytes | None = None,
    textured: bool = False,
    taken: str = "2026:01:02 03:04:05",
) -> Path:
    """A camera-like JPEG carrying EXIF (Make, Model, dates, ISO, FNumber, Orientation)."""
    exif = Image.Exif()
    exif[ExifTags.Base.Make] = "TESTCAM"
    exif[ExifTags.Base.Model] = "TC-1"
    exif[ExifTags.Base.DateTime] = taken
    exif[ExifTags.Base.Orientation] = orientation
    sub = exif.get_ifd(ExifTags.IFD.Exif)
    sub[ExifTags.Base.DateTimeOriginal] = taken
    sub[ExifTags.Base.DateTimeDigitized] = "2026:01:02 03:04:06"
    sub[ExifTags.Base.FNumber] = IFDRational(28, 10)
    sub[ExifTags.Base.ExposureTime] = IFDRational(1, 250)
    sub[ExifTags.Base.FocalLength] = IFDRational(30, 1)
    sub[ExifTags.Base.ExposureBiasValue] = IFDRational(-1, 3)
    sub[ExifTags.Base.LensModel] = "Test Lens 50mm"
    if iso is not None:
        sub[ExifTags.Base.ISOSpeedRatings] = iso
    if rich:
        exif[ExifTags.Base.Artist] = "Jane Doe"
        exif[ExifTags.Base.Copyright] = "(c) Jane Doe"
        sub[ExifTags.Base.OffsetTimeDigitized] = "+01:00"
        sub[ExifTags.Base.Flash] = 16
        sub[ExifTags.Base.WhiteBalance] = 1
        sub[ExifTags.Base.ExposureProgram] = 2
        sub[ExifTags.Base.MeteringMode] = 5
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
        gps[ExifTags.GPS.GPSLatitudeRef] = "N"
        gps[ExifTags.GPS.GPSLatitude] = (IFDRational(52, 1), IFDRational(13, 1), IFDRational(30, 1))
        gps[ExifTags.GPS.GPSLongitudeRef] = "E"
        gps[ExifTags.GPS.GPSLongitude] = (IFDRational(21, 1), IFDRational(0, 1), IFDRational(15, 1))
        gps[ExifTags.GPS.GPSAltitudeRef] = 0
        gps[ExifTags.GPS.GPSAltitude] = IFDRational(1200, 10)
        gps[ExifTags.GPS.GPSDateStamp] = "2026:01:02"
    kwargs: dict[str, object] = {"exif": exif}
    if icc is not None:
        kwargs["icc_profile"] = icc
    if textured:  # sharp content, so that the default sharpness check keeps the photo
        rng = np.random.default_rng(len(path.name))
        pixels = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
        image = Image.fromarray(pixels, "RGB")
    else:
        image = Image.new("RGB", size, (120, 80, 40))
    image.save(path, format="JPEG", **kwargs)  # type: ignore[arg-type]
    return path


@functools.lru_cache(maxsize=1)
def srgb_profile_bytes() -> bytes:
    """One sRGB profile per session: `createProfile` embeds a timestamp."""
    from PIL import ImageCms

    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def make_tiff16(path: Path, height: int = 48, width: int = 64) -> Path:
    img = (gradient_bgr(height, width) * 65535).astype(np.uint16)
    write_tiff16(path, img)
    return path


def make_jpeg_no_exif(path: Path, size: tuple[int, int] = (64, 48), noisy: bool = False) -> Path:
    if noisy:
        rng = np.random.default_rng(1)
        arr = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
        Image.fromarray(arr, "RGB").save(path, format="JPEG", quality=95)
    else:
        Image.new("RGB", size, (100, 100, 100)).save(path, format="JPEG")
    return path


@pytest.fixture(autouse=True)
def _isolated_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """No test sees the user's environment, model cache or process-wide caches.

    Tests that need a particular setting set it explicitly with `monkeypatch`.
    """
    from nightlab import faces, models, onnx_runtime, vlm
    from nightlab.tools import external, lens

    models._VERIFIED.clear()
    onnx_runtime.clear_sessions()
    faces.clear_cache()
    external._VERSIONS.clear()
    lens.clear_database()
    vlm.reset()
    if "tests/integration/" in request.node.nodeid or "tests/acceptance/" in request.node.nodeid:
        return  # the optional real-photo tests use the real setup (with clean caches)
    import os

    for name in list(os.environ):
        if name.startswith("NIGHTLAB_") or name in ("XDG_CACHE_HOME", "XDG_CONFIG_HOME"):
            monkeypatch.delenv(name)
    cache = tmp_path / "isolated-model-cache"
    monkeypatch.setenv("NIGHTLAB_MODELS_DIR", str(cache))
    monkeypatch.setattr("nightlab.tools.judge_blur._auto_hint_given", False)
    # `basic` hints once per run that the face model is missing; tests that do not check that
    # (e.g. `ctx.hints == []`) start as if it had been said already
    monkeypatch.setattr("nightlab.tools.develop_basic._faces_hint_given", True)
    # the free-space guard must not depend on the disk of the machine that runs the tests
    monkeypatch.setattr("nightlab.storage.free_bytes", lambda path: 10**12)


@pytest.fixture(autouse=True)
def _fresh_fakes(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    from tests.fakes import reset_fake_state
    from tests.lens_fakes import install_lensfun

    reset_fake_state()
    monkeypatch.setattr("nightlab.tools.judge_blur._auto_hint_given", False)
    if "tests/integration/" in request.node.nodeid or "tests/acceptance/" in request.node.nodeid:
        # the optional real-photo tests use the real library
        return
    install_lensfun(monkeypatch, lenses=())  # an empty lens database: no real data is read


@pytest.fixture
def ctx_factory():  # type: ignore[no-untyped-def]
    def make(
        options: dict[str, object] | None = None,
        source_files: list[Path] | None = None,
        kind: str = "tiff",
    ) -> ToolContext:
        return ToolContext(
            photo_id="P1",
            options=dict(options or {}),
            input_kind=kind,
            source_files=list(source_files or []),
            logger=logging.getLogger("nightlab.test"),
        )

    return make


FAKE_ANSWER = '{"score": 5, "kind": "a"}'


@pytest.fixture
def fake_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    install_llama_server(tmp_path, monkeypatch)
    paths = {"args": tmp_path / "args.txt", "pids": tmp_path / "pids.txt"}
    monkeypatch.setenv("FAKE_ARGS", str(paths["args"]))
    monkeypatch.setenv("FAKE_PID_FILE", str(paths["pids"]))
    monkeypatch.setenv("FAKE_ANSWER", FAKE_ANSWER)
    model = tmp_path / "model.gguf"
    mmproj = tmp_path / "mmproj.gguf"
    model.write_bytes(b"m")
    mmproj.write_bytes(b"p")
    paths["model"], paths["mmproj"] = model, mmproj
    return paths

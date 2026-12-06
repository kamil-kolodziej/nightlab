"""Export options: `max_side`, `metadata = "exiftool"` and the web formats."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import ExifTags, Image, features

from nightlab.config import parse_config
from nightlab.plugin import PhotoError
from nightlab.registry import Registry
from nightlab.requirements import check_requirements
from nightlab.tools.export_jpeg import JpegExport
from nightlab.tools.export_web import AvifExport, WebpExport
from nightlab.tools.imageio import write_tiff16
from tests.conftest import make_source_jpeg
from tests.fake_programs import EXIFTOOL, install_program


def tiff(tmp_path: Path, width: int = 400, height: int = 300, noisy: bool = False) -> Path:
    rng = np.random.default_rng(2)
    if noisy:
        data = rng.integers(0, 65536, (height, width, 3), dtype=np.uint16)
    else:
        data = np.tile(np.linspace(0, 65535, width, dtype=np.uint16)[None, :, None], (height, 1, 3))
    path = tmp_path / "in" / "E1.tif"
    path.parent.mkdir(exist_ok=True)
    write_tiff16(path, data)
    return path


def export(tool: Any, tmp_path: Path, ctx_factory: Any, source: Path, **options: Any) -> Path:
    out_dir = tmp_path / f"out{len(list(tmp_path.glob('out*')))}"
    out_dir.mkdir()
    sources = options.pop("sources", [])
    return tool.run(source, out_dir, ctx_factory(options, sources, "tiff"))  # type: ignore[no-any-return]


# ------------------------------------------------------------------------- max_side
def test_max_side_reduces_the_long_side(tmp_path: Path, ctx_factory: Any) -> None:
    result = export(JpegExport(), tmp_path, ctx_factory, tiff(tmp_path), max_side=200)
    with Image.open(result) as img:
        assert img.size == (200, 150)


def test_portrait_images_are_reduced_by_their_height(tmp_path: Path, ctx_factory: Any) -> None:
    result = export(JpegExport(), tmp_path, ctx_factory, tiff(tmp_path, 300, 400), max_side=200)
    with Image.open(result) as img:
        assert img.size == (150, 200)


def test_max_side_never_enlarges(tmp_path: Path, ctx_factory: Any) -> None:
    result = export(JpegExport(), tmp_path, ctx_factory, tiff(tmp_path), max_side=4000)
    with Image.open(result) as img:
        assert img.size == (400, 300)


def test_max_side_keeps_the_average_brightness(tmp_path: Path, ctx_factory: Any) -> None:
    source = tiff(tmp_path, noisy=True)
    full = export(JpegExport(), tmp_path, ctx_factory, source, sharpen=0)
    small = export(JpegExport(), tmp_path, ctx_factory, source, sharpen=0, max_side=100)
    with Image.open(full) as a, Image.open(small) as b:
        assert abs(np.asarray(a).mean() - np.asarray(b).mean()) < 3


# --------------------------------------------------------------------------- exiftool
@pytest.fixture
def fake_exiftool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    args = tmp_path / "exiftool-args.txt"
    monkeypatch.setenv("FAKE_ARGS", str(args))
    monkeypatch.setenv("FAKE_MODE", "ok")
    install_program(tmp_path, monkeypatch, "exiftool", EXIFTOOL)
    return args


def test_exiftool_copies_metadata_from_the_raw(
    tmp_path: Path, ctx_factory: Any, fake_exiftool: Path
) -> None:
    raw = tmp_path / "src" / "E1.ARW"
    raw.parent.mkdir()
    raw.write_bytes(b"raw")
    camera_jpeg = make_source_jpeg(tmp_path / "src" / "E1.JPG")
    result = export(
        JpegExport(), tmp_path, ctx_factory, tiff(tmp_path),
        metadata="exiftool", sources=[camera_jpeg, raw],
    )  # fmt: skip
    args = fake_exiftool.read_text().splitlines()
    assert args[args.index("-TagsFromFile") + 1] == str(raw)  # the RAW wins over the JPEG
    assert "-all:all" in args and "-overwrite_original" in args
    assert "-Orientation#=1" in args
    for tag in ("-PreviewImage=", "-ThumbnailImage=", "-JpgFromRaw="):
        assert tag in args
    assert args[-1] == str(result) and result.suffix == ".jpg"
    assert not any(a == "-gps:all=" for a in args)


def test_exiftool_strips_gps_when_asked(
    tmp_path: Path, ctx_factory: Any, fake_exiftool: Path
) -> None:
    jpeg = make_source_jpeg(tmp_path / "src.JPG")
    export(
        JpegExport(), tmp_path, ctx_factory, tiff(tmp_path),
        metadata="exiftool", gps="strip", sources=[jpeg],
    )  # fmt: skip
    assert "-gps:all=" in fake_exiftool.read_text().splitlines()


def test_exiftool_failure_is_a_photo_error(
    tmp_path: Path, ctx_factory: Any, fake_exiftool: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MODE", "fail")
    jpeg = make_source_jpeg(tmp_path / "src.JPG")
    with pytest.raises(PhotoError, match="File format error"):
        export(
            JpegExport(), tmp_path, ctx_factory, tiff(tmp_path),
            metadata="exiftool", sources=[jpeg],
        )  # fmt: skip


def test_exiftool_without_sources_keeps_the_basic_metadata(
    tmp_path: Path, ctx_factory: Any, fake_exiftool: Path
) -> None:
    result = export(JpegExport(), tmp_path, ctx_factory, tiff(tmp_path), metadata="exiftool")
    assert result.is_file() and not fake_exiftool.exists()


def test_basic_metadata_never_runs_exiftool(
    tmp_path: Path, ctx_factory: Any, fake_exiftool: Path
) -> None:
    jpeg = make_source_jpeg(tmp_path / "src.JPG")
    export(JpegExport(), tmp_path, ctx_factory, tiff(tmp_path), sources=[jpeg])
    assert not fake_exiftool.exists()


def test_exiftool_is_required_only_when_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    registry = Registry([JpegExport])

    def errors(options: dict[str, Any]) -> list[str]:
        data = {"steps": {"import": "link", "export": "jpeg"}, "options": {"jpeg": options}}
        return check_requirements(parse_config(data), registry, {}).errors

    assert errors({}) == [] and errors({"metadata": "basic"}) == []
    found = errors({"metadata": "exiftool"})
    assert len(found) == 1 and "exiftool" in found[0]


# --------------------------------------------------------------------- webp and avif
def test_webp_round_trip(tmp_path: Path, ctx_factory: Any) -> None:
    cam = make_source_jpeg(tmp_path / "src.JPG", orientation=6)
    result = export(WebpExport(), tmp_path, ctx_factory, tiff(tmp_path), sources=[cam])
    assert result.suffix == ".webp"
    with Image.open(result) as img:
        img.load()
        assert img.format == "WEBP" and img.size == (400, 300)
        assert img.getexif()[ExifTags.Base.Make] == "TESTCAM"
        assert img.getexif()[ExifTags.Base.Orientation] == 1


@pytest.mark.skipif(not features.check("avif"), reason="this Pillow build has no AVIF support")
def test_avif_round_trip(tmp_path: Path, ctx_factory: Any) -> None:
    result = export(AvifExport(), tmp_path, ctx_factory, tiff(tmp_path))
    assert result.suffix == ".avif"
    with Image.open(result) as img:
        img.load()
        assert img.format == "AVIF" and img.size == (400, 300)


def test_avif_without_support_is_a_clear_error(
    tmp_path: Path, ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("nightlab.tools.export_web.features.check", lambda name: False)
    with pytest.raises(PhotoError, match="AVIF"):
        export(AvifExport(), tmp_path, ctx_factory, tiff(tmp_path))


@pytest.mark.parametrize("tool_class", [WebpExport, AvifExport])
def test_web_formats_share_the_jpeg_options(
    tool_class: Any, tmp_path: Path, ctx_factory: Any
) -> None:
    tool = tool_class()
    assert tool.steps == {"export"} and tool.accepts == {"tiff", "jpeg"}
    assert tool.produces == tool.name
    assert tool.validate_options({"quality": 80, "max_side": 1000, "metadata": "basic"}) == []
    assert tool.validate_options({"quality": 0}) and tool.validate_options({"max_side": 0})
    assert tool.validate_options({"metadata": "xml"}) and tool.validate_options({"bogus": 1})
    assert tool.requirements_for({"metadata": "exiftool"}) == {"programs": ("exiftool",)}


def test_webp_quality_and_max_side(tmp_path: Path, ctx_factory: Any) -> None:
    source = tiff(tmp_path, noisy=True)
    low = export(WebpExport(), tmp_path, ctx_factory, source, quality=20)
    high = export(WebpExport(), tmp_path, ctx_factory, source, quality=95)
    assert high.stat().st_size > low.stat().st_size
    small = export(WebpExport(), tmp_path, ctx_factory, source, max_side=100)
    with Image.open(small) as img:
        assert img.size == (100, 75)


def test_jpeg_validation_of_new_options() -> None:
    check = JpegExport().validate_options
    assert check({"max_side": 2048, "metadata": "exiftool"}) == []
    assert check({"max_side": 0}) and check({"max_side": 10}) and check({"max_side": 1.5})
    assert check({"max_side": True}) and check({"metadata": "all"})


def test_exiftool_sets_the_real_pixel_size(
    tmp_path: Path, ctx_factory: Any, fake_exiftool: Path
) -> None:
    jpeg = make_source_jpeg(tmp_path / "src.JPG")
    export(
        JpegExport(), tmp_path, ctx_factory, tiff(tmp_path),
        metadata="exiftool", max_side=200, sources=[jpeg],
    )  # fmt: skip
    args = fake_exiftool.read_text().splitlines()
    assert "-ExifImageWidth=200" in args and "-ExifImageHeight=150" in args
    assert args.index("-all:all") < args.index("-ExifImageWidth=200")


def test_webp_is_reduced_to_the_format_limit_with_a_hint(
    tmp_path: Path, ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(WebpExport, "max_dimension", 100)
    ctx = ctx_factory({}, [], "tiff")
    out_dir = tmp_path / "limit"
    out_dir.mkdir()
    result = WebpExport().run(tiff(tmp_path), out_dir, ctx)
    with Image.open(result) as img:
        assert img.size == (100, 75)
    assert ctx.hints and "reduced" in ctx.hints[0] and "400x300" in ctx.hints[0]


def test_format_limits() -> None:
    assert WebpExport.max_dimension == 16383 and AvifExport.max_dimension >= 16383

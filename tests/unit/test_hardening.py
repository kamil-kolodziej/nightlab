"""Defensive behaviour: hostile reports, image size caps, tools that touch their input,
terminal output, GPS stripping and file permissions."""

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import rawpy
from PIL import Image

from nightlab.cli import main
from nightlab.fileops import replace_with_copy
from nightlab.plugin import JudgeInput, PhotoError, load_preview
from nightlab.registry import Registry
from nightlab.rejection import publish_rejected
from nightlab.report import RejectedEntry, RunReport, StepStats, escape_control
from nightlab.tools import imageio
from nightlab.tools.export_jpeg import JpegExport
from tests.conftest import make_jpeg_no_exif, make_source_jpeg, make_tiff16
from tests.fakes import make_registry
from tests.helpers import make_input, write_config
from tests.unit.test_engine import delivered, do_run, folder, listing, make_job


# ------------------------------------------------- hostile or malformed previous report
def four(tmp_path: Path) -> Any:
    return make_job(tmp_path, ["P1.JPG", "P2.JPG", "P3.JPG", "P4.JPG"], cull="reject_odd")


@pytest.mark.parametrize(
    "text",
    [
        "[" * 100_000,  # RecursionError in the JSON parser
        '{"rejected": {"P1": {"step": "cull", "tool": "t", "reason": "r",'
        ' "scores": {"a": 1e999}}}}',
        '{"rejected": {"P1": {"step": "cull", "tool": "t", "reason": "r", "scores": {"a": 1'
        + "0" * 400
        + "}}}}",
        '{"rejected": {"P1": 5}}',
        '{"rejected": {"P1": {"step": [], "tool": {}, "reason": null}}}',
        '{"rejected": []}',
        "null",
        "\x00\x01",
    ],
)
def test_hostile_report_never_crashes_a_run(tmp_path: Path, text: str) -> None:
    job, _, cfg = four(tmp_path)
    do_run(job, cfg)
    job.report_path.write_text(text)
    report = do_run(job, cfg)  # must neither raise nor fail to write the new report
    assert report.ok
    data = json.loads(job.report_path.read_text())  # strict JSON again
    assert sorted(data["rejected"]) == ["P1", "P3"]


def test_non_finite_scores_are_dropped_when_entries_are_carried_over(tmp_path: Path) -> None:
    job, _, cfg = four(tmp_path)
    do_run(job, cfg)
    job.report_path.write_text(
        '{"rejected": {"P1": {"step": "cull", "tool": "reject_odd", "reason": "odd number",'
        ' "scores": {"good": 2.5, "bad": Infinity, "worse": NaN}}}}'
    )
    do_run(job, cfg)
    entry = json.loads(job.report_path.read_text())["rejected"]["P1"]
    assert entry["reason"] == "odd number" and entry["scores"] == {"good": 2.5}


# --------------------------------------------------------------- image size caps
def test_jpeg_larger_than_the_pixel_limit_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = make_jpeg_no_exif(tmp_path / "A.jpg", (40, 30))
    monkeypatch.setattr(imageio, "MAX_PIXELS", 1000)
    with pytest.raises(PhotoError, match="too large"):
        imageio.read_image(path)
    monkeypatch.setattr(imageio, "MAX_PIXELS", 1200)
    assert imageio.read_image(path).shape[:2] == (30, 40)


def test_tiff_header_is_checked_before_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = make_tiff16(tmp_path / "A.tif", height=30, width=40)
    monkeypatch.setattr(imageio, "MAX_PIXELS", 1000)

    def never(*args: object, **kwargs: object) -> None:
        raise AssertionError("decoded before the size check")

    monkeypatch.setattr(imageio.cv2, "imdecode", never)
    with pytest.raises(PhotoError, match="too large"):
        imageio.read_image(path)


def test_decompression_bomb_warning_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = make_jpeg_no_exif(tmp_path / "A.jpg", (40, 30))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 300)  # warns above 300 px, errors above 600
    with pytest.raises(PhotoError, match=r"too large"):
        imageio.read_image(path)


def photo_of(path: Path, kind: str) -> JudgeInput:
    return JudgeInput(path.stem, path, kind, [], {})


def test_preview_refuses_huge_images(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jpeg = make_jpeg_no_exif(tmp_path / "A.jpg", (40, 30))
    tiff = make_tiff16(tmp_path / "B.tif", height=30, width=40)
    monkeypatch.setattr(imageio, "MAX_PIXELS", 1000)
    for path, kind in ((jpeg, "jpeg"), (tiff, "tiff")):
        with pytest.raises(PhotoError, match="too large"):
            load_preview(photo_of(path, kind))


def test_preview_refuses_a_huge_raw_before_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    decoded: list[bool] = []

    class FakeRaw:
        sizes = SimpleNamespace(raw_width=40000, raw_height=30000, width=40000, height=30000)

        def __enter__(self) -> "FakeRaw":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def extract_thumb(self) -> Any:
            raise rawpy.LibRawNoThumbnailError("none")

        def postprocess(self, **kwargs: Any) -> Any:
            decoded.append(True)
            return np.zeros((10, 10, 3), dtype=np.uint8)

    monkeypatch.setattr(rawpy, "imread", lambda path: FakeRaw())
    raw = tmp_path / "A.ARW"
    raw.write_bytes(b"raw")
    with pytest.raises(PhotoError, match="too large"):
        load_preview(photo_of(raw, "raw"))
    assert decoded == []


def test_default_pixel_limit() -> None:
    assert imageio.MAX_PIXELS == 120_000_000


# ------------------------------------------------- tools must not modify their inputs
def test_processing_tool_that_writes_to_its_input_fails_the_photo(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG"], local="in_place_writer")
    report = do_run(job, cfg)
    assert [(p.step, p.photo) for p in report.problems] == [("local", "A")]
    assert "modified its input" in report.problems[0].message
    assert delivered(job) == []


def test_judge_that_writes_to_the_source_files_fails_the_photo(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG"], cull="source_tamperer")
    report = do_run(job, cfg)
    assert [p.photo for p in report.problems] == ["A"]
    assert "modified its input" in report.problems[0].message
    assert listing(folder(job, "cull")) == []


def test_well_behaved_tools_are_not_flagged(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG", "B.JPG"], local='["fake_a", "fake_b"]')
    assert do_run(job, cfg).ok


# -------------------------------------------------- _rejected/ never overwrites real files
def test_publish_refuses_to_replace_a_real_file(tmp_path: Path) -> None:
    step = tmp_path / "02_cull"
    (step / "_rejected").mkdir(parents=True)
    (tmp_path / "A.ARW").write_bytes(b"raw")
    (tmp_path / "A.JPG").write_bytes(b"jpg")
    mine = step / "_rejected" / "A.JPG"
    mine.write_bytes(b"my own edit")
    with pytest.raises(PhotoError, match="real file"):
        publish_rejected(step, "A", [tmp_path / "A.ARW", tmp_path / "A.JPG"])
    assert mine.read_bytes() == b"my own edit"
    assert not (step / "_rejected" / "A.ARW").exists()  # rolled back
    assert [p.name for p in step.iterdir()] == ["_rejected"]


def test_publish_still_replaces_an_existing_symlink(tmp_path: Path) -> None:
    step = tmp_path / "02_cull"
    (step / "_rejected").mkdir(parents=True)
    (tmp_path / "A.JPG").write_bytes(b"new")
    (tmp_path / "old.JPG").write_bytes(b"old")
    os.symlink(tmp_path / "old.JPG", step / "_rejected" / "A.JPG")
    publish_rejected(step, "A", [tmp_path / "A.JPG"])
    assert (step / "_rejected" / "A.JPG").read_bytes() == b"new"


# ---------------------------------------------------------- terminal escape injection
def test_escape_control_characters() -> None:
    assert escape_control("plain text ü") == "plain text ü"
    assert escape_control("a\x1b[31mred\x07\x00") == "a\\x1b[31mred\\x07\\x00"
    assert escape_control("tab\there\nnext") == "tab\\x09here\\x0anext"
    assert escape_control("a\nb", keep_newlines=True) == "a\nb"
    assert escape_control("x‮y") == "x\\u202ey"  # bidi override
    assert escape_control("\x9b31m") == "\\x9b31m"  # C1 control (8-bit CSI)


def hostile_report() -> RunReport:
    report = RunReport(steps=[StepStats("cull", "blur\x1b[2J", done=1, new=1, rejected=1)])
    entry = RejectedEntry("A\x1b]0;pwned\x07", "cull", "blur", "bad\x1b[31m", {}, "2026")
    report.new_rejections.append(entry)
    report.rejected[entry.photo] = entry
    from nightlab.report import HintEntry, PhotoProblem

    report.hints.append(HintEntry("A\x1b", "cull", "t\x1b", "hint\x1b[1m"))
    report.problems.append(PhotoProblem("cull", "A\x1b", "oops\x1b[0m"))
    return report


def test_console_output_neutralises_control_characters() -> None:
    text = hostile_report().render() + "\n" + hostile_report().render_problems()
    assert "\x1b" not in text and "\x07" not in text
    assert "\\x1b" in text


def test_report_json_keeps_the_raw_values(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    hostile_report().write_json(path)
    data = json.loads(path.read_text())
    assert "A\x1b]0;pwned\x07" in data["rejected"]
    assert data["last_run"]["hints"][0]["text"] == "hint\x1b[1m"


def test_cli_prints_no_raw_escape_sequences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(Registry, "from_entry_points", classmethod(lambda cls: make_registry()))
    inp = make_input(tmp_path / "in", ["P1\x1b[31m.JPG", "P2.JPG"])
    cfg = write_config(tmp_path / "c.toml", cull="reject_odd")
    out = tmp_path / "out"
    main(["run", "-i", str(inp), "-o", str(out), "-c", str(cfg), "-v"])
    captured = capsys.readouterr()
    assert "\x1b" not in captured.out and "\x1b" not in captured.err
    assert "P1" in captured.out


# ------------------------------------------------------------------ GPS privacy option
def gps_of(path: Path) -> dict[int, Any]:
    from PIL import ExifTags

    with Image.open(path) as img:
        return dict(img.getexif().get_ifd(ExifTags.IFD.GPSInfo))


def run_export(tmp_path: Path, ctx_factory: Any, options: dict[str, object]) -> Path:
    cam = make_source_jpeg(tmp_path / "A.JPG", orientation=1, rich=True)
    src = make_tiff16(tmp_path / "A.tif")
    out_dir = tmp_path / f"o{len(options)}{options.get('gps', '')}"
    out_dir.mkdir()
    return JpegExport().run(src, out_dir, ctx_factory(options, [cam]))


def test_gps_is_kept_by_default(tmp_path: Path, ctx_factory: Any) -> None:
    assert gps_of(run_export(tmp_path, ctx_factory, {}))
    assert gps_of(run_export(tmp_path, ctx_factory, {"gps": "keep"}))


def test_gps_can_be_stripped_and_the_rest_of_the_metadata_stays(
    tmp_path: Path, ctx_factory: Any
) -> None:
    from PIL import ExifTags

    out = run_export(tmp_path, ctx_factory, {"gps": "strip"})
    assert gps_of(out) == {}
    with Image.open(out) as img:
        assert img.getexif()[ExifTags.Base.Make] == "TESTCAM"


@pytest.mark.parametrize("value", ["remove", True, 1, None])
def test_gps_option_validation(value: object) -> None:
    assert JpegExport().validate_options({"gps": value})
    assert JpegExport().validate_options({"gps": "keep"}) == []
    assert JpegExport().validate_options({"gps": "strip"}) == []


# ---------------------------------------------------------- materialised copies editable
def test_materialised_copy_is_owner_writable_even_if_the_original_is_not(
    tmp_path: Path,
) -> None:
    original = tmp_path / "orig.jpg"
    original.write_bytes(b"data")
    original.chmod(0o444)
    link = tmp_path / "A.jpg"
    os.symlink(original, link)
    replace_with_copy(link)
    assert not link.is_symlink() and link.read_bytes() == b"data"
    assert stat.S_IMODE(link.stat().st_mode) & stat.S_IWUSR
    assert stat.S_IMODE(original.stat().st_mode) == 0o444


def test_tiff_wider_than_16_bit_is_refused_before_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cv2
    import numpy as np

    from nightlab.plugin import PhotoError

    ok, encoded = cv2.imencode(".tif", np.zeros((8, 8, 3), dtype=np.float32))
    assert ok
    path = tmp_path / "float.tif"
    path.write_bytes(encoded.tobytes())

    def forbidden(*args: object) -> None:
        raise AssertionError("must not be decoded")

    monkeypatch.setattr(imageio.cv2, "imdecode", forbidden)
    with pytest.raises(PhotoError, match="32-bit"):
        imageio.read_image(path)


@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
def test_8_and_16_bit_tiffs_are_still_read(tmp_path: Path, dtype: str) -> None:
    import cv2
    import numpy as np

    ok, encoded = cv2.imencode(".tif", np.zeros((8, 8, 3), dtype=dtype))
    assert ok
    path = tmp_path / "ok.tif"
    path.write_bytes(encoded.tobytes())
    assert imageio.read_image(path).dtype == np.dtype(dtype)

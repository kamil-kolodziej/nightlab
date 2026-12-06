"""Paths are made absolute early, so that no tool ever sees a relative (or dash-led) file name."""

import os
from pathlib import Path
from typing import Any

import pytest

from nightlab.cli import main
from nightlab.tools.develop_darktable import DarktableDevelop
from nightlab.tools.export_jpeg import JpegExport
from tests.conftest import make_source_jpeg, make_tiff16
from tests.fake_programs import DARKTABLE, EXIFTOOL, install_program
from tests.helpers import write_config


def test_relative_dash_named_output_and_input_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "-in").mkdir()
    make_source_jpeg(tmp_path / "-in" / "A.JPG", orientation=1, size=(160, 120), textured=True)
    config = write_config(tmp_path / "c.toml")
    code = main(["run", "--input=-in", "--output=-x", f"--config={config}"])
    assert code == 0
    assert (tmp_path / "-x" / "A.JPG").is_file() or (tmp_path / "-x" / "A.jpg").is_file()
    assert main(["run", "--output=-x", f"--config={config}"]) == 0  # second run, relative again


def test_exiftool_gets_absolute_files_after_double_dash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    args = tmp_path / "args.txt"
    monkeypatch.setenv("FAKE_ARGS", str(args))
    monkeypatch.setenv("FAKE_MODE", "ok")
    install_program(tmp_path, monkeypatch, "exiftool", EXIFTOOL)
    monkeypatch.chdir(tmp_path)
    make_tiff16(tmp_path / "-in.tif")
    source = make_source_jpeg(tmp_path / "-src.JPG")
    out = tmp_path / "-out"
    out.mkdir()
    ctx = ctx_factory({"metadata": "exiftool"}, [Path("-src.JPG")], "tiff")
    JpegExport().run(Path("-in.tif"), Path("-out"), ctx)
    lines = args.read_text().splitlines()
    assert lines[lines.index("-TagsFromFile") + 1] == str(source)
    assert lines[-2] == "--" and os.path.isabs(lines[-1]) and lines[-1].endswith("-in.jpg")


def test_darktable_gets_absolute_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    args = tmp_path / "args.txt"
    monkeypatch.setenv("FAKE_ARGS", str(args))
    monkeypatch.setenv("FAKE_TIFF", str(make_tiff16(tmp_path / "t.tif")))
    monkeypatch.setenv("FAKE_MODE", "ok")
    install_program(tmp_path, monkeypatch, "darktable-cli", DARKTABLE)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "-raw.ARW").write_bytes(b"raw")
    (tmp_path / "-o").mkdir()
    ctx = ctx_factory({}, [Path("-raw.ARW")], "raw")
    DarktableDevelop().run(Path("-raw.ARW"), Path("-o"), ctx)
    lines = args.read_text().splitlines()
    core = lines.index("--core")
    files = [a for a in lines[:core] if not a.startswith("--")]
    assert files and all(os.path.isabs(f) for f in files)
    assert all(
        os.path.isabs(lines[i + 1])
        for i, a in enumerate(lines)
        if a in ("--configdir", "--cachedir")
    )

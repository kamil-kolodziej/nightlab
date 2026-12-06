"""WebP and AVIF files are an output-only kind: delivered, never imported."""

from pathlib import Path

import pytest

from nightlab.cli import main
from nightlab.config import default_config_path, load_config, parse_config, validate
from nightlab.kinds import INPUT_KINDS, kind_of
from nightlab.photos import scan_folder, supported_files
from nightlab.registry import Registry
from tests.conftest import make_source_jpeg
from tests.helpers import write_config


def test_kinds_by_extension() -> None:
    assert kind_of(Path("a.webp")) == "webp" and kind_of(Path("A.AVIF")) == "avif"
    assert INPUT_KINDS == ("raw", "tiff", "jpeg")


def test_they_are_not_imported_from_the_input_folder(tmp_path: Path) -> None:
    (tmp_path / "a.webp").write_bytes(b"x")
    (tmp_path / "b.JPG").write_bytes(b"x")
    assert [p.name for p in supported_files(tmp_path)] == ["b.JPG"]


def test_they_are_seen_in_step_and_output_folders(tmp_path: Path) -> None:
    (tmp_path / "a.webp").write_bytes(b"x")
    photo = scan_folder(tmp_path)["a"]
    assert photo.kind == "webp" and photo.working_file.name == "a.webp"


def test_deliver_accepts_them() -> None:
    deliver = Registry.from_entry_points().get("deliver", "copy")
    assert {"webp", "avif"} <= set(deliver.accepts)


def test_config_chain_with_webp_export(tmp_path: Path) -> None:
    config = write_config(tmp_path / "c.toml", develop="basic", export="webp")
    assert validate(load_config(config), Registry.from_entry_points()) == []
    data = {"steps": {"import": "link", "develop": "basic", "export": "webp", "deliver": "copy"}}
    assert validate(parse_config(data), Registry.from_entry_points()) == []
    assert validate(load_config(default_config_path()), Registry.from_entry_points()) == []


def test_run_delivers_a_webp(tmp_path: Path) -> None:
    inp = tmp_path / "in"
    inp.mkdir()
    make_source_jpeg(inp / "A.JPG", orientation=1, size=(160, 120), textured=True)
    config = write_config(tmp_path / "c.toml", develop="basic", export="webp")
    out = tmp_path / "out"
    assert main(["run", "--input", str(inp), "--output", str(out), "--config", str(config)]) == 0
    assert (out / "A.webp").is_file()
    assert main(["run", "--output", str(out), "--config", str(config)]) == 0  # idempotent
    assert sorted(p.name for p in out.iterdir() if not p.name.startswith(".")) == ["A.webp"]


@pytest.mark.parametrize("name", ["webp", "avif"])
def test_tools_listing_mentions_the_formats(name: str) -> None:
    infos = {(i.name, i.steps): i for i in Registry.from_entry_points().all()}
    assert infos[(name, ("export",))].produces == name


def test_dry_run_counts_only_importable_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp = tmp_path / "in"
    inp.mkdir()
    make_source_jpeg(inp / "A.JPG", orientation=1, size=(160, 120), textured=True)
    (inp / "B.webp").write_bytes(b"x")
    (inp / "C.avif").write_bytes(b"x")
    config = write_config(tmp_path / "c.toml")
    out = tmp_path / "out"
    args = ["run", "--input", str(inp), "--output", str(out), "--config", str(config)]
    assert main([*args, "--dry-run"]) == 0
    lines = capsys.readouterr().out.splitlines()
    deliver = next(ln for ln in lines if ln.startswith("deliver"))
    assert deliver.split()[3] == "1"  # one new photo: the JPEG

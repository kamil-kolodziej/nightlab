"""The `darktable` develop tool, driven through a fake `darktable-cli` script."""

import os
from pathlib import Path
from typing import Any

import pytest

from nightlab import engine
from nightlab.config import load_config, parse_config, validate
from nightlab.job import create_job
from nightlab.plugin import PhotoError
from nightlab.registry import Registry
from nightlab.requirements import check_requirements
from nightlab.tools.develop_darktable import DarktableDevelop, _bring_into
from nightlab.tools.imageio import read_image
from tests.conftest import make_tiff16
from tests.fake_programs import DARKTABLE, install_program
from tests.fakes import make_registry
from tests.helpers import make_input, write_config


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    tiff = make_tiff16(tmp_path / "fake-output.tif")
    args = tmp_path / "args.txt"
    monkeypatch.setenv("FAKE_TIFF", str(tiff))
    monkeypatch.setenv("FAKE_ARGS", str(args))
    monkeypatch.setenv("FAKE_MODE", "ok")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    install_program(tmp_path, monkeypatch, "darktable-cli", DARKTABLE)
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "IMG 1.ARW").write_bytes(b"raw-bytes")
    out = tmp_path / "out"
    out.mkdir()
    return {"args": args, "inbox": inbox, "out": out}


def recorded(env: dict[str, Path]) -> list[str]:
    return env["args"].read_text().splitlines()


def run(env: dict[str, Path], ctx_factory: Any, **options: Any) -> Path:
    raw = env["inbox"] / "IMG 1.ARW"
    ctx = ctx_factory(options, [raw], "raw")
    return DarktableDevelop().run(raw, env["out"], ctx)


def test_declaration() -> None:
    tool = DarktableDevelop()
    assert tool.name == "darktable" and tool.steps == {"develop"}
    assert tool.accepts == {"raw"} and tool.produces == "tiff"
    assert tool.requires_programs == ("darktable-cli",)
    assert not getattr(tool, "requires_models", ()) and not getattr(tool, "requires_packages", ())


def test_produces_a_tiff_named_after_the_stem(env: dict[str, Path], ctx_factory: Any) -> None:
    result = run(env, ctx_factory)
    assert result == env["out"] / "IMG 1.tif"
    assert read_image(result).dtype.name == "uint16"
    assert sorted(p.name for p in env["out"].iterdir()) == ["IMG 1.tif"]  # no leftovers


def test_argument_list_is_exact_and_has_no_shell(
    env: dict[str, Path], ctx_factory: Any, tmp_path: Path
) -> None:
    run(env, ctx_factory, xmp="none")
    args = recorded(env)
    assert args[0].endswith("IMG 1.ARW") and args[0] != str(env["inbox"] / "IMG 1.ARW")
    assert args[1].endswith("IMG 1.tif")
    core = args.index("--core")
    assert args[2:core] == []  # no style, no sidecar
    tail = args[core + 1 :]
    assert "--configdir" in tail and "--cachedir" in tail
    assert tail[tail.index("--library") + 1] == ":memory:"
    assert "write_sidecar_files=never" in tail
    assert "plugins/imageio/format/tiff/bpp=16" in tail
    assert str(tmp_path / "home") not in " ".join(args)  # the user's configuration is not used


def test_private_config_directory_is_removed(env: dict[str, Path], ctx_factory: Any) -> None:
    run(env, ctx_factory)
    args = recorded(env)
    configdir = Path(args[args.index("--configdir") + 1])
    assert not configdir.exists() and not configdir.parent.exists()


def test_style_uses_the_user_configuration(
    env: dict[str, Path], ctx_factory: Any, tmp_path: Path
) -> None:
    make_user_config(tmp_path / "home" / ".config")
    run(env, ctx_factory, style="my style", use_user_config=True)
    args = recorded(env)
    core = args.index("--core")
    assert args[args.index("--style") + 1] == "my style" and args.index("--style") < core
    configdir = Path(args[args.index("--configdir") + 1])
    assert configdir != tmp_path / "home" / ".config" / "darktable"  # never the real directory
    assert args[args.index("--library") + 1] == ":memory:"


def test_sidecar_next_to_the_source_is_passed(env: dict[str, Path], ctx_factory: Any) -> None:
    (env["inbox"] / "IMG 1.ARW.xmp").write_text("<xmp/>")
    run(env, ctx_factory)
    args = recorded(env)
    assert args[1].endswith(".xmp") and args[2].endswith("IMG 1.tif")
    assert (env["inbox"] / "IMG 1.ARW.xmp").read_text() == "<xmp/>"


def test_xmp_none_ignores_the_sidecar(env: dict[str, Path], ctx_factory: Any) -> None:
    (env["inbox"] / "IMG 1.ARW.xmp").write_text("<xmp/>")
    run(env, ctx_factory, xmp="none")
    assert not any(a.endswith(".xmp") for a in recorded(env))


def test_symlinked_source_finds_the_sidecar_of_the_original(
    env: dict[str, Path], ctx_factory: Any, tmp_path: Path
) -> None:
    (env["inbox"] / "IMG 1.ARW.xmp").write_text("<xmp/>")
    job = tmp_path / "job"
    job.mkdir()
    link = job / "IMG 1.ARW"
    link.symlink_to(env["inbox"] / "IMG 1.ARW")
    ctx = ctx_factory({}, [link], "raw")
    DarktableDevelop().run(link, env["out"], ctx)
    assert any(a.endswith(".xmp") for a in recorded(env))


def test_no_xmp_is_written_next_to_the_original(
    env: dict[str, Path], ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MODE", "writexmp")
    before = sorted(os.listdir(env["inbox"]))
    run(env, ctx_factory)
    assert sorted(os.listdir(env["inbox"])) == before
    assert (env["inbox"] / "IMG 1.ARW").read_bytes() == b"raw-bytes"


def test_work_copy_is_a_separate_file_with_the_original_times(tmp_path: Path) -> None:
    source = tmp_path / "IMG_1.ARW"
    source.write_bytes(b"raw-bytes")
    os.utime(source, ns=(1_600_000_000_000_000_000, 1_600_000_000_000_000_000))
    work = tmp_path / "work"
    work.mkdir()
    copy = _bring_into(work, source)
    assert copy.read_bytes() == b"raw-bytes"
    assert copy.stat().st_ino != source.stat().st_ino
    assert source.stat().st_nlink == 1
    assert copy.stat().st_mtime_ns == source.stat().st_mtime_ns


def test_failure_reports_stderr(
    env: dict[str, Path], ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MODE", "fail")
    with pytest.raises(PhotoError, match="something went wrong") as info:
        run(env, ctx_factory)
    assert "exit code 3" in str(info.value)
    assert list(env["out"].iterdir()) == []


def test_timeout_kills_the_program(
    env: dict[str, Path], ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MODE", "hang")
    with pytest.raises(PhotoError, match=r"timed out after 0\.5 s"):
        run(env, ctx_factory, timeout=0.5)
    assert list(env["out"].iterdir()) == []


def test_missing_output_is_an_error(
    env: dict[str, Path], ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MODE", "nooutput")
    with pytest.raises(PhotoError, match="did not produce"):
        run(env, ctx_factory)


def test_renamed_output_is_found(
    env: dict[str, Path], ctx_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MODE", "rename")  # darktable adds _01 if the name is taken
    assert run(env, ctx_factory) == env["out"] / "IMG 1.tif"


def test_option_validation() -> None:
    check = DarktableDevelop().validate_options
    assert check({"style": "s", "use_user_config": True, "xmp": "none", "timeout": 60}) == []
    assert any("use_user_config" in m for m in check({"style": "s"}))
    assert check({"style": "-bad", "use_user_config": True}) and check({"style": ""})
    assert check({"xmp": "maybe"}) and check({"timeout": 0}) and check({"timeout": True})
    assert check({"use_user_config": "yes"}) and check({"bogus": 1})


def test_missing_program_is_a_requirement_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-here"))
    config = parse_config({"steps": {"import": "link", "develop": "darktable"}})
    result = check_requirements(config, Registry([DarktableDevelop]), {})
    assert len(result.errors) == 1 and "darktable-cli" in result.errors[0]


def test_work_folder_name_is_covered_by_the_stale_sweep(
    env: dict[str, Path], ctx_factory: Any, tmp_path: Path
) -> None:
    from nightlab.clean import _STEP_TEMP

    run(env, ctx_factory)
    work = Path(Path(f"{env['args']}.cwd").read_text().strip())
    assert _STEP_TEMP.fullmatch(work.name), work.name


def make_user_config(base: Path) -> Path:
    folder = base / "darktable"
    (folder / "styles").mkdir(parents=True)
    (folder / "darktablerc").write_text("original rc\n")
    (folder / "data.db").write_bytes(b"styles live here")
    (folder / "library.db").write_bytes(b"the real library")
    (folder / "styles" / "mine.dtstyle").write_text("<style/>")
    return folder


def snapshot(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_user_config_is_copied_and_the_original_is_never_touched(
    env: dict[str, Path], ctx_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = make_user_config(tmp_path / "home" / ".config")
    before = snapshot(real)
    monkeypatch.setenv("FAKE_MODE", "writeconfig")  # darktable scribbles into its configdir
    run(env, ctx_factory, style="mine", use_user_config=True)
    assert snapshot(real) == before
    args = recorded(env)
    assert Path(args[args.index("--configdir") + 1]) != real
    listing = Path(f"{env['args']}.cfg").read_text().split()
    assert {"darktablerc", "data.db", "styles"} <= set(listing)
    assert "library.db" not in listing  # the library is not needed (and not copied)


def test_user_config_respects_xdg_config_home(
    env: dict[str, Path], ctx_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_user_config(tmp_path / "xdg")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    run(env, ctx_factory, style="s", use_user_config=True)
    assert "data.db" in Path(f"{env['args']}.cfg").read_text().split()


def test_relative_xdg_config_home_is_ignored(
    env: dict[str, Path], ctx_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_user_config(tmp_path / "home" / ".config")
    monkeypatch.setenv("XDG_CONFIG_HOME", "relative/dir")
    run(env, ctx_factory, style="s", use_user_config=True)
    assert "data.db" in Path(f"{env['args']}.cfg").read_text().split()


def test_missing_user_config_is_a_clear_error(env: dict[str, Path], ctx_factory: Any) -> None:
    with pytest.raises(PhotoError, match="darktable configuration"):
        run(env, ctx_factory, style="s", use_user_config=True)


def test_locked_configuration_gets_a_clear_message(
    env: dict[str, Path], ctx_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_user_config(tmp_path / "home" / ".config")
    monkeypatch.setenv("FAKE_MODE", "locked")
    with pytest.raises(PhotoError, match="close darktable"):
        run(env, ctx_factory, style="s", use_user_config=True)


def test_the_engine_develops_a_raw_on_the_same_filesystem_and_leaves_it_alone(
    env: dict[str, Path], tmp_path: Path
) -> None:
    """The batch guard compares the RAW's status change time: a hard link to it in the
    working folder (new link count) would fail every photo as "modified its input"."""
    inp = make_input(tmp_path / "in", ["A.ARW"])
    cfg = write_config(tmp_path / "cfg.toml", develop="darktable")
    config = load_config(cfg)
    validate(config, make_registry(DarktableDevelop))
    job = create_job(tmp_path / "job", inp, cfg, config, make_registry(DarktableDevelop))
    assert os.stat(inp / "A.ARW").st_dev == os.stat(job.root).st_dev  # same filesystem
    report = engine.run(job, load_config(cfg), make_registry(DarktableDevelop))
    assert [p.message for p in report.problems] == []
    assert (job.output / "A.tif").is_file()
    assert os.stat(inp / "A.ARW").st_nlink == 1
    assert (inp / "A.ARW").read_bytes() == b"content-of-A.ARW"

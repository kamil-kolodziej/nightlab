import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import ExifTags, Image

from nightlab.cli import main
from tests.conftest import make_source_jpeg
from tests.helpers import write_config


def make_inputs(folder: Path, names: tuple[str, ...] = ("A.JPG", "B.JPG")) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for number, name in enumerate(names):
        # sharp images taken minutes apart: the default culling keeps every photo
        make_source_jpeg(
            folder / name,
            orientation=1,
            size=(800, 600),
            textured=True,
            taken=f"2026:01:02 03:{number:02d}:05",
        )
    return folder


def visible(out: Path) -> list[str]:
    return sorted(p.name for p in out.iterdir() if not p.name.startswith("."))


def test_run_creates_job_and_delivers(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    inp = make_inputs(tmp_path / "in")
    out = tmp_path / "out"
    assert main(["run", "--input", str(inp), "--output", str(out)]) == 0
    assert visible(out) == ["A.jpg", "B.jpg"]
    with Image.open(out / "A.jpg") as img:
        assert img.getexif()[ExifTags.Base.Make] == "TESTCAM"
    stdout = capsys.readouterr().out
    assert "step" in stdout and "deliver" in stdout and "errors" in stdout
    report = json.loads((out / ".nightlab" / "report.json").read_text())
    assert report["last_run"]["steps"][-1]["new"] == 2
    # originals untouched
    assert sorted(p.name for p in inp.iterdir()) == ["A.JPG", "B.JPG"]


def test_second_run_is_noop(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    inp = make_inputs(tmp_path / "in")
    out = tmp_path / "out"
    main(["run", "--input", str(inp), "--output", str(out)])
    capsys.readouterr()
    assert main(["run", "--input", str(inp), "--output", str(out)]) == 0
    assert "WARNING" not in capsys.readouterr().err
    report = json.loads((out / ".nightlab" / "report.json").read_text())
    assert all(not s["new"] for s in report["last_run"]["steps"] if s["new"] is not None)


def test_invalid_config_exit_1_nothing_created(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp = make_inputs(tmp_path / "in")
    out = tmp_path / "out"
    cfg = write_config(tmp_path / "bad.toml", develop="none", export="jpeg")
    assert main(["run", "--input", str(inp), "--output", str(out), "--config", str(cfg)]) == 1
    assert not out.exists()
    assert "export" in capsys.readouterr().err


def test_photo_failure_exit_1_with_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp = make_inputs(tmp_path / "in", ("A.JPG",))
    (inp / "bad.jpg").write_bytes(b"this is not a jpeg")
    out = tmp_path / "out"
    assert main(["run", "--input", str(inp), "--output", str(out)]) == 1
    captured = capsys.readouterr()
    assert "bad" in captured.out + captured.err
    assert "deliver" in captured.out
    assert visible(out) == ["A.jpg"]


def test_dry_run_creates_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    inp = make_inputs(tmp_path / "in")
    out = tmp_path / "out"
    assert main(["run", "--input", str(inp), "--output", str(out), "--dry-run"]) == 0
    assert not out.exists()
    stdout = capsys.readouterr().out
    assert "dry run" in stdout.lower()
    deliver_line = next(line for line in stdout.splitlines() if line.startswith("deliver"))
    assert deliver_line.split()[3] == "2"  # new


COMPARED = ("new", "waiting", "errors")


def summary_rows(stdout: str) -> dict[str, dict[str, str]]:
    """The rows of the printed summary table, by step, as {column: cell}."""
    lines = stdout.splitlines()
    start = next(i for i, line in enumerate(lines) if line.split()[:2] == ["step", "tool"])
    header = lines[start].split()
    rows: dict[str, dict[str, str]] = {}
    for line in lines[start + 1 :]:
        cells = line.split()
        if len(cells) != len(header):  # the table ends at the first other line
            break
        rows[cells[0]] = dict(zip(header, cells, strict=True))
    return rows


def test_dry_run_matches_real_run_on_new_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp = make_inputs(tmp_path / "in")
    out = tmp_path / "out"
    assert main(["run", "--input", str(inp), "--output", str(out), "--dry-run"]) == 0
    assert not out.exists()
    planned = summary_rows(capsys.readouterr().out)
    assert main(["run", "--input", str(inp), "--output", str(out)]) == 0
    steps = json.loads((out / ".nightlab" / "report.json").read_text())["last_run"]["steps"]
    assert list(planned) == [s["step"] for s in steps]
    assert steps[-1]["step"] == "deliver" and steps[-1]["new"] == 2  # not a trivial match
    for real in steps:
        # `done` and `rejected` are left out: a dry run cannot know what the judges reject,
        # and the real run removes intermediate files after delivery
        expected = {k: "-" if real[k] is None else str(real[k]) for k in COMPARED}
        row = planned[real["step"]]
        assert row["tool"] == real["tool"]
        assert {k: row[k] for k in expected} == expected, real["step"]


def test_dry_run_on_existing_job_writes_nothing(tmp_path: Path) -> None:
    inp = make_inputs(tmp_path / "in")
    out = tmp_path / "out"
    cfg = write_config(tmp_path / "c.toml", cull="manual")
    main(["run", "--input", str(inp), "--output", str(out), "--config", str(cfg)])
    before = sorted(str(p) for p in out.rglob("*"))
    assert main(["run", "--output", str(out), "--dry-run"]) == 0
    assert sorted(str(p) for p in out.rglob("*")) == before


def make_job_without_snapshot(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A job with a manual cull gate whose `pipeline.toml` was deleted: (input, output, config)."""
    inp = make_inputs(tmp_path / "in")
    out = tmp_path / "out"
    cfg = write_config(tmp_path / "c.toml", cull="manual")
    assert main(["run", "--input", str(inp), "--output", str(out), "--config", str(cfg)]) == 0
    (out / ".nightlab" / "pipeline.toml").unlink()
    return inp, out, cfg


def tree_contents(root: Path) -> dict[str, bytes | None]:
    """Every path under `root` with its bytes (None for a directory)."""
    return {
        str(p.relative_to(root)): None if p.is_dir() else p.read_bytes() for p in root.rglob("*")
    }


def test_missing_job_snapshot_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp, out, _ = make_job_without_snapshot(tmp_path)
    make_inputs(inp, ("C.JPG",))  # a new photo that a silent default run would deliver
    before = tree_contents(out)
    capsys.readouterr()
    assert main(["run", "--output", str(out)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:")
    assert str(out / ".nightlab" / "pipeline.toml") in err
    assert "--config" in err
    assert tree_contents(out) == before


def test_missing_job_snapshot_is_reported_by_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = make_job_without_snapshot(tmp_path)
    before = tree_contents(out)
    capsys.readouterr()
    assert main(["run", "--output", str(out), "--dry-run"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:")
    assert str(out / ".nightlab" / "pipeline.toml") in err
    assert "--config" in err
    assert tree_contents(out) == before


def test_missing_job_snapshot_with_config_runs_and_is_not_recreated(tmp_path: Path) -> None:
    _, out, cfg = make_job_without_snapshot(tmp_path)
    assert main(["run", "--output", str(out), "--config", str(cfg)]) == 0
    assert visible(out) == []  # the manual cull gate of `cfg` held the photos back
    assert not (out / ".nightlab" / "pipeline.toml").exists()


def test_job_snapshot_that_is_a_directory_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = make_job_without_snapshot(tmp_path)
    (out / ".nightlab" / "pipeline.toml").mkdir()
    before = tree_contents(out)
    capsys.readouterr()
    assert main(["run", "--output", str(out)]) == 1
    err = capsys.readouterr().err
    assert str(out / ".nightlab" / "pipeline.toml") in err
    assert "--config" in err
    assert tree_contents(out) == before


def test_missing_input_on_new_job(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out"
    assert main(["run", "--output", str(out)]) == 1
    assert "--input" in capsys.readouterr().err
    assert not (out / ".nightlab").exists()


def test_nonexistent_input_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "--input", str(tmp_path / "nope"), "--output", str(tmp_path / "o")]) == 1
    assert "does not exist" in capsys.readouterr().err


def test_clean_yes(tmp_path: Path) -> None:
    inp = make_inputs(tmp_path / "in")
    out = tmp_path / "out"
    main(["run", "--input", str(inp), "--output", str(out)])
    assert main(["clean", "--output", str(out), "--yes"]) == 0
    for folder in (out / ".nightlab").glob("0*_*"):
        assert list(folder.iterdir()) == []
    assert visible(out) == ["A.jpg", "B.jpg"]


def test_clean_without_yes_and_no_tty_aborts_when_reasons(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    inp = make_inputs(tmp_path / "in")
    out = tmp_path / "out"
    cfg = write_config(tmp_path / "c.toml", cull="manual")
    main(["run", "--input", str(inp), "--output", str(out), "--config", str(cfg)])
    before = sorted(str(p) for p in out.rglob("*"))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert main(["clean", "--output", str(out)]) == 1
    assert "--yes" in capsys.readouterr().err
    assert sorted(str(p) for p in out.rglob("*")) == before


def test_clean_no_reasons_needs_no_confirmation(tmp_path: Path) -> None:
    inp = make_inputs(tmp_path / "in")
    out = tmp_path / "out"
    main(["run", "--input", str(inp), "--output", str(out)])
    assert main(["clean", "--output", str(out)]) == 0


def test_clean_interactive_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inp = make_inputs(tmp_path / "in")
    out = tmp_path / "out"
    cfg = write_config(tmp_path / "c.toml", cull="manual")
    main(["run", "--input", str(inp), "--output", str(out), "--config", str(cfg)])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    assert main(["clean", "--output", str(out)]) == 1
    assert (out / ".nightlab" / "01_import" / "A.JPG").is_symlink()
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    assert main(["clean", "--output", str(out)]) == 0
    assert list((out / ".nightlab" / "01_import").iterdir()) == []


def test_clean_without_job(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["clean", "--output", str(tmp_path), "--yes"]) == 1
    assert "no nightlab job" in capsys.readouterr().err


def test_tools_lists_builtins(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["tools"]) == 0
    stdout = capsys.readouterr().out
    for name in ("link", "copy", "basic", "clahe", "jpeg"):
        assert name in stdout
    assert "develop" in stdout and "deliver" in stdout


def test_verbose_enables_debug_and_run_log_appends(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp = make_inputs(tmp_path / "in")
    out = tmp_path / "out"
    main(["run", "--input", str(inp), "--output", str(out)])
    assert "DEBUG" not in capsys.readouterr().err
    main(["run", "--output", str(out), "-v"])
    assert "DEBUG" in capsys.readouterr().err
    log_text = (out / ".nightlab" / "run.log").read_text()
    assert log_text.count("run started") == 2


def test_usage_error_exit_2() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["run"])
    assert exc.value.code == 2


def test_subprocess_smoke(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "nightlab", "tools"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0
    assert "basic" in result.stdout

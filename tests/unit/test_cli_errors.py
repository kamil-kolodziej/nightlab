"""CLI error handling: OS errors, interrupts and signals."""

import json
import signal
import sys
from pathlib import Path

import pytest

from nightlab.cli import main
from nightlab.registry import Registry
from nightlab.tools.base import ToolContext
from tests.fakes import EDIT_STEPS, _Base, make_registry
from tests.helpers import hidden_files, make_input, write_config
from tests.unit.test_cli import make_inputs


def test_cli_oserror_on_output_parent(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    inp = make_inputs(tmp_path / "in")
    blocker = tmp_path / "file.txt"
    blocker.write_text("x")
    assert main(["run", "--input", str(inp), "--output", str(blocker / "out")]) == 1
    assert capsys.readouterr().err.startswith("error:")


def test_cli_unwritable_run_log(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    inp = make_inputs(tmp_path / "in")
    out = tmp_path / "out"
    main(["run", "--input", str(inp), "--output", str(out)])
    (out / ".nightlab" / "run.log").unlink()
    (out / ".nightlab" / "run.log").mkdir()
    capsys.readouterr()
    assert main(["run", "--output", str(out)]) == 1
    assert "error:" in capsys.readouterr().err


def _use_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Registry, "from_entry_points", classmethod(lambda cls: make_registry()))


def test_cli_keyboard_interrupt_exit_130(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use_fakes(monkeypatch)
    inp = make_input(tmp_path / "in", ["A.jpg"])
    cfg = write_config(tmp_path / "c.toml", local="interrupter")
    out = tmp_path / "out"
    code = main(["run", "-i", str(inp), "-o", str(out), "-c", str(cfg)])
    assert code == 130
    assert "interrupted" in capsys.readouterr().err
    assert (
        json.loads((out / ".nightlab" / "report.json").read_text())["last_run"]["interrupted"]
        is True
    )


def test_cli_sigterm_cleans_up_and_exits_143(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_fakes(monkeypatch)
    inp = make_input(tmp_path / "in", ["A.jpg"])
    cfg = write_config(tmp_path / "c.toml", local="terminator")
    out = tmp_path / "out"
    previous = signal.getsignal(signal.SIGTERM)
    assert main(["run", "-i", str(inp), "-o", str(out), "-c", str(cfg)]) == 143
    assert signal.getsignal(signal.SIGTERM) == previous  # handler restored
    assert hidden_files(out / ".nightlab") == []


def test_cli_full_disk_exits_1_with_the_message_and_a_partial_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use_fakes(monkeypatch)
    monkeypatch.setattr("nightlab.storage.free_bytes", lambda path: 2 * 10**9)
    inp = make_input(tmp_path / "in", ["A.jpg", "B.jpg"])
    cfg = write_config(tmp_path / "c.toml", local="fake_a")
    out = tmp_path / "out"
    code = main(["run", "-i", str(inp), "-o", str(out), "-c", str(cfg)])
    assert code == 1
    err = capsys.readouterr().err
    assert "error: not enough disk space: 2.0 GB free, need about 5.0 GB" in err
    last = json.loads((out / ".nightlab" / "report.json").read_text())["last_run"]
    assert last["interrupted"] is True and last["stopped"].startswith("not enough disk space")
    assert last["errors"] == []


def test_non_utf8_config_is_a_config_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp = make_input(tmp_path / "in", ["A.jpg"])
    cfg = tmp_path / "c.toml"
    cfg.write_bytes("# zdjęcia\n[steps]\n".encode("cp1250"))
    out = tmp_path / "out"
    assert main(["run", "-i", str(inp), "-o", str(out), "-c", str(cfg)]) == 1
    err = capsys.readouterr().err
    assert "invalid configuration" in err and "UTF-8" in err
    assert not out.exists()


class Exiter(_Base):
    """A misbehaving plugin tool that calls sys.exit(0)."""

    name = "exiter"
    steps = EDIT_STEPS

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        sys.exit(0)


def test_a_tool_calling_sys_exit_does_not_report_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        Registry, "from_entry_points", classmethod(lambda cls: make_registry(Exiter))
    )
    inp = make_input(tmp_path / "in", ["A.jpg"])
    cfg = write_config(tmp_path / "c.toml", local="exiter")
    out = tmp_path / "out"
    assert main(["run", "-i", str(inp), "-o", str(out), "-c", str(cfg)]) == 1
    err = capsys.readouterr().err
    assert "terminated" not in err
    assert "exit" in err

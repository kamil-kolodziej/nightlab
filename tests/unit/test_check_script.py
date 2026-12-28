"""`scripts/check.sh`, run with a fake `uv`: no real check is started."""

import subprocess
from pathlib import Path

import pytest

from tests.fake_programs import install_program

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check.sh"

CHECKS = [
    "run ruff check .",
    "run ruff format --check .",
    "run mypy src",
    "run pytest",
]

#: A fake `uv`: appends its arguments to $FAKE_CALLS and its folder to $FAKE_CWD; the call
#: whose arguments equal $FAKE_FAIL prints $FAKE_OUTPUT (no newline) and exits with
#: $FAKE_STATUS.
UV = r"""#!/bin/sh
printf '%s\n' "$*" >> "$FAKE_CALLS"
pwd -P >> "$FAKE_CWD"
if [ "$*" = "$FAKE_FAIL" ]; then
  printf '%s' "${FAKE_OUTPUT:-}"
  exit "$FAKE_STATUS"
fi
exit 0
"""


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    install_program(tmp_path, monkeypatch, "uv", UV)
    paths = {"calls": tmp_path / "calls.txt", "cwd": tmp_path / "cwd.txt"}
    monkeypatch.setenv("FAKE_CALLS", str(paths["calls"]))
    monkeypatch.setenv("FAKE_CWD", str(paths["cwd"]))
    monkeypatch.delenv("FAKE_FAIL", raising=False)
    return paths


def run_check(command: str | Path = SCRIPT, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(command)], cwd=cwd, capture_output=True, text=True, timeout=60)


def test_runs_the_four_checks_in_order(fake_uv: dict[str, Path]) -> None:
    result = run_check()

    assert result.returncode == 0, result.stderr
    assert fake_uv["calls"].read_text().splitlines() == CHECKS
    assert result.stdout.splitlines()[-1] == "check: OK (ruff check, ruff format, mypy, pytest)"


@pytest.mark.parametrize(("position", "status"), [(0, 1), (1, 2), (2, 3), (3, 5)])
def test_stops_at_the_first_failing_check(
    fake_uv: dict[str, Path], monkeypatch: pytest.MonkeyPatch, position: int, status: int
) -> None:
    monkeypatch.setenv("FAKE_FAIL", CHECKS[position])
    monkeypatch.setenv("FAKE_STATUS", str(status))

    result = run_check()

    assert result.returncode == status
    assert fake_uv["calls"].read_text().splitlines() == CHECKS[: position + 1]
    assert result.stdout.splitlines()[-1] == f"check: FAILED (exit {status}): uv {CHECKS[position]}"


def test_runs_the_checks_in_the_repository_root(fake_uv: dict[str, Path], tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    result = run_check(cwd=elsewhere)

    assert result.returncode == 0, result.stderr
    assert fake_uv["cwd"].read_text().splitlines() == [str(ROOT)] * 4


def test_cdpath_does_not_change_the_repository_root(
    fake_uv: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `cd scripts/..` with CDPATH set would land in the decoy
    (tmp_path / "decoy" / "scripts").mkdir(parents=True)
    monkeypatch.setenv("CDPATH", str(tmp_path / "decoy"))

    result = run_check("scripts/check.sh")

    assert result.returncode == 0, result.stderr
    assert fake_uv["cwd"].read_text().splitlines() == [str(ROOT)] * 4


def test_result_is_on_its_own_line_after_unfinished_output(
    fake_uv: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    # a check that dies in the middle of a line, e.g. a killed pytest
    monkeypatch.setenv("FAKE_FAIL", "run pytest")
    monkeypatch.setenv("FAKE_STATUS", "137")
    monkeypatch.setenv("FAKE_OUTPUT", "....")

    result = run_check()

    assert result.returncode == 137
    assert result.stdout.splitlines()[-1] == "check: FAILED (exit 137): uv run pytest"

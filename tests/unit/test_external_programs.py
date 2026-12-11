"""Running external programs: no shell, timeouts, no orphans."""

import os
import stat
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from nightlab.plugin import PhotoError
from nightlab.tools import external

SLEEPER = """#!/bin/sh
echo $$ > "$1"
sleep 30 &
echo $! > "$1.child"
wait
"""


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def gone(pid: int, timeout: float = 5.0) -> bool:
    """Whether the process is gone within `timeout` seconds.

    A killed process needs a moment to die and to be reaped, so the check waits for it
    instead of looking right after the signal.
    """
    deadline = time.monotonic() + timeout
    while alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    return not alive(pid)


def make_sleeper(tmp_path: Path) -> Path:
    script = tmp_path / "sleeper.sh"
    script.write_text(SLEEPER)
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def test_interrupt_kills_the_whole_process_group_and_reraises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = make_sleeper(tmp_path)
    pidfile = tmp_path / "pid"
    real_popen = subprocess.Popen

    class Interrupted(real_popen):  # type: ignore[type-arg]
        def communicate(self, *args: Any, **kwargs: Any) -> Any:
            if not getattr(self, "_seen", False):
                self._seen = True
                for _ in range(100):  # wait until the script has started its child
                    if (tmp_path / "pid.child").exists():
                        break
                    import time

                    time.sleep(0.05)
                raise KeyboardInterrupt
            return super().communicate(*args, **kwargs)

    monkeypatch.setattr(external.subprocess, "Popen", Interrupted)
    with pytest.raises(KeyboardInterrupt):
        external.run_program([str(script), str(pidfile)], timeout=60)
    parent = int(pidfile.read_text())
    child = int((tmp_path / "pid.child").read_text())
    assert gone(parent) and gone(child)


def test_timeout_still_raises_a_photo_error(tmp_path: Path) -> None:
    script = make_sleeper(tmp_path)
    with pytest.raises(PhotoError, match="timed out"):
        external.run_program([str(script), str(tmp_path / "p")], timeout=2.0)
    assert gone(int((tmp_path / "p.child").read_text()))

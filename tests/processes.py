"""Helpers for tests that start processes and check that they are gone."""

import os
import time
from pathlib import Path


def state(pid: int) -> str | None:
    """The state letter from `/proc/<pid>/stat` ("Z" is a zombie); None if there is no such
    process or `/proc` is not available."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except OSError:  # no such process (also while it disappears), or no /proc
        return None
    return text.rsplit(")", 1)[1].split()[0]


def alive(pid: int) -> bool:
    """True while the process runs. A killed process that nobody has reaped yet (a zombie)
    is dead: an orphan is reaped by init or a subreaper, which can be late under load."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return state(pid) != "Z"


def assert_gone(*pids: int, timeout: float = 5.0) -> None:
    """Fail unless every process is gone (or a zombie) within `timeout` seconds."""
    deadline = time.monotonic() + timeout
    while True:
        running = [pid for pid in pids if alive(pid)]
        if not running:
            return
        if time.monotonic() >= deadline:
            states = ", ".join(f"{pid} is still running (state {state(pid)})" for pid in running)
            raise AssertionError(states)
        time.sleep(0.01)

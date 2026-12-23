"""The process helpers the other tests rely on: a zombie is dead, a live process is not."""

import signal
import subprocess
import time
from pathlib import Path

import pytest

from tests.processes import alive, assert_gone, state

pytestmark = pytest.mark.skipif(
    not Path("/proc/self/stat").exists(), reason="needs /proc to tell a zombie from a live process"
)


def wait_for_zombie(pid: int) -> None:
    for _ in range(200):
        if state(pid) == "Z":
            return
        time.sleep(0.01)
    raise AssertionError("the child never became a zombie")


def test_a_zombie_is_not_alive() -> None:
    child = subprocess.Popen(["true"])  # exits at once and stays a zombie until waited for
    try:
        wait_for_zombie(child.pid)
        assert not alive(child.pid)
    finally:
        child.wait()


def test_a_sleeping_process_is_alive() -> None:
    child = subprocess.Popen(["sleep", "30"])
    try:
        assert alive(child.pid)
    finally:
        child.send_signal(signal.SIGKILL)
        child.wait()


def test_assert_gone_accepts_a_zombie_and_a_process_that_dies_soon() -> None:
    zombie = subprocess.Popen(["true"])
    dying = subprocess.Popen(["sleep", "0.5"])
    try:
        wait_for_zombie(zombie.pid)
        assert_gone(zombie.pid, timeout=5)
        started = time.monotonic()
        assert_gone(dying.pid, timeout=5)  # it is waited for, not checked once
        assert time.monotonic() - started < 4
    finally:
        zombie.wait()
        dying.wait()


def test_assert_gone_fails_for_a_live_process() -> None:
    child = subprocess.Popen(["sleep", "30"])
    try:
        with pytest.raises(AssertionError, match=rf"{child.pid} is still running"):
            assert_gone(child.pid, timeout=0.3)
    finally:
        child.send_signal(signal.SIGKILL)
        child.wait()

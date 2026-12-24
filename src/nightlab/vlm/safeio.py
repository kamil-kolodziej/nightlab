"""Private-file helpers of the llama.cpp server: log and pid files that never follow symlinks."""

import errno
import os
from pathlib import Path


def write_private_file(path: Path, data: bytes) -> None:
    """Create `path` (0600) with `data`, replacing whatever entry is there, symlinks included,
    without ever writing through one."""
    path.unlink(missing_ok=True)  # unlink removes a symlink itself, never its target
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags, 0o600)
    try:
        try:
            rest = memoryview(data)
            while rest:  # os.write may write less than it was given
                written = os.write(fd, rest)
                if written <= 0:
                    raise OSError(errno.EIO, "nothing could be written", str(path))
                rest = rest[written:]
        finally:
            os.close(fd)
    except BaseException:
        path.unlink(missing_ok=True)  # never leave a partial file behind
        raise


def open_private_log(path: Path) -> int:
    """A fresh append-only read/write log file (0600); the previous log, if any, is rotated to
    `<name>.1` (a rename never follows a symlink, and replaces one at the target)."""
    previous = path.with_name(path.name + ".1")
    if os.path.lexists(path):
        os.replace(path, previous)
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_APPEND
    return os.open(path, flags | getattr(os, "O_CLOEXEC", 0), 0o600)


def remove_entry(path: Path) -> None:
    """Remove a file or symlink entry (never what a symlink points to)."""
    path.unlink(missing_ok=True)

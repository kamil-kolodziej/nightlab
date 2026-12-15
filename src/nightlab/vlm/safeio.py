"""Small-file helpers that never follow symlinks and never block on special files."""

import errno
import logging
import os
import stat
from pathlib import Path

log = logging.getLogger(__name__)

#: Cache entries, notes and pidfiles are tiny; anything larger is not ours.
MAX_SMALL_FILE = 1024 * 1024


def read_small_file(path: Path, limit: int = MAX_SMALL_FILE) -> bytes | None:
    """The content of a regular file of at most `limit` bytes, else None.

    The file is opened without following symlinks and without blocking (a FIFO planted in a
    folder nightlab reads from must not hang a run). A missing file is None silently, anything
    else that is not usable (symlink, FIFO, device, directory, too large) is None with a warning.
    """
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENXIO, errno.EACCES, errno.EISDIR):
            log.warning("ignoring %s: it cannot be read safely (%s)", path, exc.strerror)
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            log.warning("ignoring %s: not a regular file of at most %d bytes", path, limit)
            return None
        with os.fdopen(fd, "rb", closefd=False) as handle:
            data = handle.read(limit + 1)
    except OSError:
        return None
    finally:
        os.close(fd)
    return data if len(data) <= limit else None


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

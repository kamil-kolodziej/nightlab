"""Small, careful file operations used by the engine."""

import errno
import logging
import os
import shutil
import stat
import tempfile
from collections.abc import Iterable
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


def umask_mode() -> int:
    """File mode for newly created user-facing files: 0o666 minus the process umask."""
    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask


def symlink_to_real(working: Path, dest: Path) -> None:
    os.symlink(os.path.realpath(working), dest)


def replace_with_copy(link: Path) -> None:
    """Atomically replace a symlink by a real copy of its target."""
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-materialise-", dir=link.parent)
    os.close(fd)
    try:
        shutil.copyfile(link, tmp_name)
        shutil.copystat(link, tmp_name)
        # the copy exists to be edited: it must be writable even if the original is not
        os.chmod(tmp_name, stat.S_IMODE(os.stat(tmp_name).st_mode) | stat.S_IWUSR)
        os.replace(tmp_name, link)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def snapshot(paths: Iterable[Path]) -> dict[str, tuple[int, int, int, int] | None]:
    """(size, mtime_ns, inode, ctime_ns) of the real file behind every path (None if it
    cannot be examined).

    Taken before and after a tool runs, it reveals tools that write to their input, for
    example through a symlink to an original. The inode and the status change time (which
    no program can set back) also reveal a same-size rewrite whose modification time was
    restored, and a replacement by another file.
    """
    state: dict[str, tuple[int, int, int, int] | None] = {}
    for path in paths:
        real = os.path.realpath(path)
        try:
            info = os.stat(real)
            state[real] = (info.st_size, info.st_mtime_ns, info.st_ino, info.st_ctime_ns)
        except OSError:
            state[real] = None
    return state


def same_content(first: Path, second: Path) -> bool:
    """Are both paths (symlinks followed) regular files with identical bytes?"""
    try:
        info_a, info_b = os.stat(first), os.stat(second)
        if not (stat.S_ISREG(info_a.st_mode) and stat.S_ISREG(info_b.st_mode)):
            return False
        if info_a.st_size != info_b.st_size:
            return False
        with open(first, "rb") as a, open(second, "rb") as b:
            while True:
                chunk = a.read(1 << 20)
                if chunk != b.read(1 << 20):
                    return False
                if not chunk:
                    return True
    except OSError:
        return False


def link_no_overwrite(source: Path, target: Path) -> bool:
    """Atomically publish a copy of `source` as `target` without ever overwriting.

    The content is first written completely (and fsynced) to a hidden temp file in the
    target folder, so a crash can never leave a truncated `target`. Then the final name
    is claimed with `os.link`, which fails if it exists. If hard links are unsupported,
    an existence check followed by `os.rename` is used (tiny race window: a file created
    by another process between check and rename would be replaced).
    Returns False if `target` already exists.
    """
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-deliver-", dir=target.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst, open(source, "rb") as src:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fchmod(dst.fileno(), umask_mode())  # mkstemp creates 0600
            os.fsync(dst.fileno())
        try:
            os.link(tmp, target)
            return True
        except FileExistsError:
            return False
        except OSError:
            pass  # hard links unsupported on this filesystem
        if os.path.lexists(target):
            return False
        os.rename(tmp, target)
        return True
    finally:
        tmp.unlink(missing_ok=True)

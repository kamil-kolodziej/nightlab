"""Disk usage of a job: the `[storage]` settings, the free-space guard and the removal of
intermediate files.

A processing step publishes a new file for a photo; the older real files of that photo in
earlier automatic step folders are then superseded. They are deleted (unless the user asked
to keep them), never the originals, never anything in the import folder, in a selection or
manual folder, in `_rejected/`, and never through a symlink.
"""

import errno
import math
import os
import shutil
import stat
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nightlab.kinds import kind_of
from nightlab.published import PublishedLog

TIFF_COMPRESSIONS = ("deflate", "lzw", "none")
GIGABYTE = 10**9
#: Estimated size of the next write when the input is not an image whose size is known
#: (a RAW file becomes a 16-bit TIFF of tens of megapixels).
UNKNOWN_WRITE_BYTES = 250 * 10**6
_ALLOWED_KEYS = ("keep_intermediates", "clean_delivered", "tiff_compression", "min_free_gb")


@dataclass(frozen=True)
class StorageSettings:
    """The `[storage]` table of the configuration."""

    #: keep the files of every step instead of only the latest one
    keep_intermediates: bool = False
    #: delete the intermediate files of a photo when it has been delivered (unless set, this
    #: follows `keep_intermediates`: keeping everything also means keeping it after delivery)
    clean_delivered: bool = True
    tiff_compression: str = "deflate"
    #: the run stops when less than this is free on the job's filesystem (0 = no minimum)
    min_free_gb: float = 5.0


def parse_storage_table(table: Any) -> tuple[StorageSettings, list[str]]:
    """The settings of a `[storage]` table and the problems found in it."""
    if not isinstance(table, dict):
        return StorageSettings(), ["[storage] must be a table"]
    errors = [
        f"[storage]: unknown key {key!r} (allowed: {', '.join(_ALLOWED_KEYS)})"
        for key in table
        if key not in _ALLOWED_KEYS
    ]
    values: dict[str, Any] = {}
    for key in ("keep_intermediates", "clean_delivered"):
        if key in table:
            if isinstance(table[key], bool):
                values[key] = table[key]
            else:
                errors.append(f"[storage] {key} must be true or false")
    if "tiff_compression" in table:
        if table["tiff_compression"] in TIFF_COMPRESSIONS:
            values["tiff_compression"] = table["tiff_compression"]
        else:
            errors.append(
                f"[storage] tiff_compression must be one of {', '.join(TIFF_COMPRESSIONS)}"
            )
    if "min_free_gb" in table:
        value = table["min_free_gb"]
        if (
            isinstance(value, int | float)
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
        ):
            values["min_free_gb"] = float(value)
        else:
            errors.append("[storage] min_free_gb must be a number from 0 (no minimum) upwards")
    if "clean_delivered" not in values and values.get("keep_intermediates"):
        values["clean_delivered"] = False  # keeping everything means keeping it after delivery
    return StorageSettings(**values), errors


class DiskSpaceError(Exception):
    """The disk is (nearly) full: a problem of the whole run, not of one photo."""


def free_bytes(path: Path) -> int:
    """Free space (for a normal user) on the filesystem that holds `path`."""
    return shutil.disk_usage(path).free


def check_free_space(path: Path, min_free_gb: float, need_bytes: int = 0) -> None:
    """Raise `DiskSpaceError` unless `need_bytes` can be written and `min_free_gb` is still free
    afterwards."""
    free = free_bytes(path)
    needed = min_free_gb * GIGABYTE + float(need_bytes)
    if free < needed:
        raise DiskSpaceError(
            f"not enough disk space: {free / GIGABYTE:.1f} GB free, "
            f"need about {needed / GIGABYTE:.1f} GB"
        )


def same_filesystem(first: Path, second: Path) -> bool:
    """Do the two existing paths lie on the same filesystem?"""
    return os.stat(first).st_dev == os.stat(second).st_dev


def is_out_of_space(exc: BaseException | None) -> bool:
    """Is `exc`, or one of the exceptions it was raised from, a full-disk error?"""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def estimate_write_bytes(path: Path) -> int:
    """About how much the next output made from `path` needs (an uncompressed 16-bit RGB
    image of the same size, which is more than a compressed TIFF or a JPEG takes)."""
    from nightlab.tools.imageio import open_checked, tiff_dimensions

    try:
        kind = kind_of(path)
        if kind == "tiff":
            width, height = tiff_dimensions(path)
            return width * height * 6
        if kind == "jpeg":
            with open_checked(path) as image:
                return image.width * image.height * 6
    except Exception:  # an unreadable file fails properly when the tool opens it
        return UNKNOWN_WRITE_BYTES
    return UNKNOWN_WRITE_BYTES


def _job_folders(folders: Sequence[Path], job_root: Path) -> list[Path]:
    """The folders that are real directories directly inside `job_root` (not links)."""
    root = Path(os.path.realpath(job_root))
    return [
        folder
        for folder in folders
        if not folder.is_symlink()
        and folder.is_dir()
        and Path(os.path.realpath(folder)) == root / folder.name
    ]


@contextmanager
def _open_folder(folder: Path) -> Iterator[int | None]:
    """A descriptor of `folder`, opened without following a link in the last place (None if it
    is one, or is gone). Entries are then examined and removed relative to the descriptor, so
    a folder swapped for a link after the check cannot redirect a deletion."""
    try:
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        yield None
        return
    try:
        yield fd
    finally:
        os.close(fd)


def _names_of(fd: int, stem: str) -> list[str]:
    names = [n for n in os.listdir(fd) if not n.startswith(".")]
    return [n for n in names if Path(n).stem == stem and kind_of(Path(n)) is not None]


def remove_intermediates(
    folders: Sequence[Path],
    stem: str,
    job_root: Path,
    published: "PublishedLog",
    removed_paths: list[Path] | None = None,
) -> int:
    """Delete the files of photo `stem` that nightlab itself wrote into `folders`.

    Only regular files that match the record of what nightlab published (same inode, size and
    modification time) are removed: never a symlink, a directory, a hidden file, or a file the
    user placed, restored or edited. Only folders that are real directories directly inside
    `job_root` are touched, and entries are examined and deleted relative to the opened folder.
    Returns the count; the real paths of the deleted files are appended to `removed_paths`.
    """
    removed = 0
    for folder in _job_folders(folders, job_root):
        with _open_folder(folder) as fd:
            if fd is None:
                continue
            real_folder = Path(os.path.realpath(folder))
            for name in _names_of(fd, stem):
                try:
                    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                    if not published.owns_entry(folder.name, name, info):
                        continue
                    os.unlink(name, dir_fd=fd)
                except FileNotFoundError:
                    continue
                published.forget_entry(folder.name, name)
                removed += 1
                if removed_paths is not None:
                    removed_paths.append(real_folder / name)
    published.save()
    return removed


def remove_dangling_links(
    folders: Sequence[Path], stem: str, job_root: Path, deleted: Sequence[Path]
) -> int:
    """Remove the symlinks of photo `stem` in `folders` whose target is one of the files
    nightlab has just deleted (`deleted`, real paths) and no longer exists. Only links to a file
    nightlab itself published are removed: a link you made by hand, to a file that was never
    nightlab's, stays. Links are never followed and are removed relative to the opened folder."""
    wanted = {os.path.normpath(str(path)) for path in deleted}
    removed = 0
    for folder in _job_folders(folders, job_root):
        if not wanted:
            break
        with _open_folder(folder) as fd:
            if fd is None:
                continue
            real_folder = os.path.realpath(folder)
            for name in _names_of(fd, stem):
                try:
                    if not stat.S_ISLNK(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode):
                        continue
                    target = os.readlink(name, dir_fd=fd)
                    if os.path.normpath(os.path.join(real_folder, target)) not in wanted:
                        continue
                    try:
                        os.stat(name, dir_fd=fd)  # follows the link: only a missing target counts
                        continue
                    except FileNotFoundError:
                        pass
                    os.unlink(name, dir_fd=fd)
                except FileNotFoundError:
                    continue
                removed += 1
    return removed


def settings_from(table: Mapping[str, Any] | None) -> StorageSettings:
    """Settings from an already validated table."""
    return parse_storage_table(dict(table or {}))[0]

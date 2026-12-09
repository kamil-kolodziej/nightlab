"""A record of the files nightlab itself wrote into the step folders.

Cleanup of superseded intermediates deletes only files that match a record (same inode, size
and modification time). A file the user placed or restored into a step folder, or edited after
nightlab wrote it, does not match and is never deleted. The record is
`.nightlab/published.json`, written atomically and read like the model-answer cache (never
through a symlink, never a large or special file); a damaged record means "nothing is ours".
"""

import json
import logging
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

from nightlab.tools.base import umask_mode
from nightlab.vlm.safeio import read_small_file

log = logging.getLogger(__name__)

FORMAT = 1
Entry = tuple[int, int, int]  # inode, size, mtime_ns


class PublishedLog:
    """The files nightlab published, keyed by `<step folder>/<file name>`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._entries: dict[str, Entry] = self._load()
        self._dirty = False

    def _load(self) -> dict[str, Entry]:
        raw = read_small_file(self.path)
        if raw is None:
            return {}
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            return {}
        files = data.get("files") if isinstance(data, dict) else None
        if not isinstance(files, dict):
            return {}
        entries: dict[str, Entry] = {}
        for key, value in files.items():
            try:
                entries[str(key)] = (
                    int(value["inode"]),
                    int(value["size"]),
                    int(value["mtime_ns"]),
                )
            except (TypeError, KeyError, ValueError):
                continue
        return entries

    @staticmethod
    def _key(file: Path) -> str:
        return f"{file.parent.name}/{file.name}"

    @staticmethod
    def _identity(file: Path) -> Entry | None:
        try:
            info = os.lstat(file)
        except OSError:
            return None
        if not stat.S_ISREG(info.st_mode):
            return None
        return info.st_ino, info.st_size, info.st_mtime_ns

    def record(self, file: Path) -> None:
        """Note that nightlab has just written the regular file `file`. The record is kept in
        memory until `save()` (once per photo and step, not once per change)."""
        identity = self._identity(file)
        if identity is None:
            return
        self._entries[self._key(file)] = identity
        self._dirty = True

    def owns(self, file: Path) -> bool:
        """Is `file` exactly what nightlab wrote?"""
        identity = self._identity(file)
        return identity is not None and self._entries.get(self._key(file)) == identity

    def owns_entry(self, folder: str, name: str, info: os.stat_result) -> bool:
        """Is the directory entry `name` of the step folder `folder`, which was examined with
        `info` (an `lstat`-style result), exactly what nightlab wrote?"""
        if not stat.S_ISREG(info.st_mode):
            return False
        return self._entries.get(f"{folder}/{name}") == (
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
        )

    def forget_entry(self, folder: str, name: str) -> None:
        if self._entries.pop(f"{folder}/{name}", None) is not None:
            self._dirty = True

    def forget(self, file: Path) -> None:
        if self._entries.pop(self._key(file), None) is not None:
            self._dirty = True

    def save(self) -> None:
        """Write the record atomically if it changed (a failure to save only means that the
        files are never cleaned up)."""
        if not self._dirty:
            return
        data: dict[str, Any] = {
            "format": FORMAT,
            "files": {
                key: {"inode": inode, "size": size, "mtime_ns": mtime}
                for key, (inode, size, mtime) in sorted(self._entries.items())
            },
        }
        tmp_name = ""
        try:
            fd, tmp_name = tempfile.mkstemp(prefix=".published-", dir=self.path.parent)
            os.fchmod(fd, umask_mode())
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle)
            os.replace(tmp_name, self.path)
            self._dirty = False
        except OSError as exc:
            log.warning("could not save %s: %s", self.path.name, exc)
            if tmp_name:
                Path(tmp_name).unlink(missing_ok=True)

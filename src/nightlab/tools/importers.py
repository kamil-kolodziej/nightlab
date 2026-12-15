"""Import tools: `link` (symlink) and `copy` (copy2) files from the input folder.

Option `rename = "date"` prefixes the file names with the capture time
(`YYYYMMDD-HHMMSS-<original stem>`); files of one photo (RAW + JPEG) share the new stem.
"""

import logging
import os
import shutil
from collections import Counter
from collections.abc import Collection
from datetime import datetime
from pathlib import Path
from typing import Any

from nightlab.photos import supported_files
from nightlab.tools.base import ToolContext, check_unknown_options
from nightlab.tools.exif import read_metadata

log = logging.getLogger(__name__)

RENAME_MODES = ("none", "date")


def date_prefix(files: list[Path]) -> str | None:
    """`YYYYMMDD-HHMMSS` of DateTimeOriginal of a photo's files (RAW preferred), or None."""
    taken = read_metadata(files).datetime_original
    if not taken:
        return None
    try:
        moment = datetime.strptime(taken.strip(), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    if moment.year < 1000:  # strftime would not pad it to four digits
        return None
    return moment.strftime("%Y%m%d-%H%M%S")


class _ImportBase:
    name = ""
    steps = frozenset({"import"})
    needs_input = True
    #: `run_import` takes `only`, so the job can import just the files added to its input
    imports_selected = True

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(options, {"rename"})
        if options.get("rename", "none") not in RENAME_MODES:
            errors.append(f"rename must be one of {', '.join(RENAME_MODES)}")
        return errors

    def run_import(
        self,
        input_dir: Path,
        import_dir: Path,
        ctx: ToolContext,
        only: Collection[str] | None = None,
    ) -> list[Path]:
        """Import the supported files of `input_dir` (only those named in `only`, if given).
        An entry that already exists in `import_dir` is never overwritten."""
        files = supported_files(input_dir)
        if only is not None:
            files = [source for source in files if source.name in only]
        targets = self._target_names(files, ctx.options.get("rename", "none"))
        created = []
        for source in files:
            target = import_dir / targets[source]
            if os.path.lexists(target):
                log.warning("%s: %s already exists in the import folder", source.name, target.name)
                continue
            self._transfer(source, target)
            created.append(target)
        return created

    @staticmethod
    def _target_names(files: list[Path], rename: str) -> dict[Path, str]:
        """File name in the job for each source file; raises `JobError` on a clash."""
        from nightlab.job import JobError  # local import: job depends on the tool registry

        names = {source: source.name for source in files}
        if rename == "date":
            by_stem: dict[str, list[Path]] = {}
            for source in files:
                by_stem.setdefault(source.stem, []).append(source)
            for stem, group in by_stem.items():
                prefix = date_prefix(group)
                if prefix is None:
                    log.warning("%s: no capture date found; keeping the original name", stem)
                    continue
                for source in group:
                    names[source] = f"{prefix}-{source.name}"
        clashes = sorted(name for name, n in Counter(names.values()).items() if n > 1)
        if clashes:
            raise JobError(
                "several input files would get the same name after renaming: " + ", ".join(clashes)
            )
        # photos whose names differ only in case are one name on NTFS, exFAT or macOS disks
        spellings: dict[str, set[str]] = {}
        for name in names.values():
            stem = Path(name).stem
            spellings.setdefault(stem.casefold(), set()).add(stem)
        case_clashes = sorted(
            source.name
            for source in files
            if len(spellings[Path(names[source]).stem.casefold()]) > 1
        )
        if case_clashes:
            raise JobError(
                "input photos whose names differ only in letter case: "
                + ", ".join(case_clashes)
                + " (on a case-insensitive disk such as NTFS or exFAT they would overwrite each"
                " other); rename them and retry"
            )
        return names

    def _transfer(self, source: Path, target: Path) -> None:
        raise NotImplementedError


class LinkImport(_ImportBase):
    name = "link"

    def _transfer(self, source: Path, target: Path) -> None:
        os.symlink(source.resolve(), target)


class CopyImport(_ImportBase):
    name = "copy"
    #: the job needs room for the files (the job checks the free space before it imports)
    copies_files = True

    def _transfer(self, source: Path, target: Path) -> None:
        shutil.copy2(source, target)

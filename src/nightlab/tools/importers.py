"""Import tools: `link` (symlink) and `copy` (copy2) files from the input folder."""

import os
import shutil
from pathlib import Path
from typing import Any

from nightlab.photos import supported_files
from nightlab.tools.base import ToolContext, check_unknown_options


class _ImportBase:
    name = ""
    steps = frozenset({"import"})
    needs_input = True

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return check_unknown_options(options, ())

    def run_import(self, input_dir: Path, import_dir: Path, ctx: ToolContext) -> list[Path]:
        created = []
        for source in supported_files(input_dir):
            target = import_dir / source.name
            self._transfer(source, target)
            created.append(target)
        return created

    def _transfer(self, source: Path, target: Path) -> None:
        raise NotImplementedError


class LinkImport(_ImportBase):
    name = "link"

    def _transfer(self, source: Path, target: Path) -> None:
        os.symlink(source.resolve(), target)


class CopyImport(_ImportBase):
    name = "copy"

    def _transfer(self, source: Path, target: Path) -> None:
        shutil.copy2(source, target)

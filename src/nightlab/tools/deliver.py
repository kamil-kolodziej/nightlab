"""Deliver tool: copy the working file's content into the output root."""

import shutil
from pathlib import Path
from typing import Any

from nightlab.tools.base import ToolContext, check_unknown_options


class CopyDeliver:
    name = "copy"
    steps = frozenset({"deliver"})
    accepts = frozenset({"raw", "tiff", "jpeg", "webp", "avif"})
    produces: str | None = None

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return check_unknown_options(options, ())

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        # copyfile follows symlinks, so the result is always a regular file
        target = out_dir / input_path.name
        shutil.copyfile(input_path, target)
        return target

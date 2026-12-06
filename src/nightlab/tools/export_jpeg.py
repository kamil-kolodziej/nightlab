"""`jpeg` export tool: optional resize and unsharp mask, JPEG at a given quality, metadata."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nightlab.tools.base import ToolContext
from nightlab.tools.export_common import (
    copy_metadata_with_exiftool,
    render,
    requirements_for,
    unsharp,
    validate_options,
)
from nightlab.tools.imageio import write_jpeg

__all__ = ["JpegExport", "unsharp"]


class JpegExport:
    name = "jpeg"
    steps = frozenset({"export"})
    accepts = frozenset({"tiff", "jpeg"})
    produces: str | None = "jpeg"

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return validate_options(options)

    def requirements_for(self, options: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
        return requirements_for(options)

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        quality = int(ctx.options.get("quality", 92))
        rendered = render(input_path, ctx)
        output = out_dir / f"{input_path.stem}.jpg"
        write_jpeg(output, rendered.image, quality, rendered.exif, rendered.icc)
        if ctx.options.get("metadata", "basic") == "exiftool":
            copy_metadata_with_exiftool(output, ctx)
        return output

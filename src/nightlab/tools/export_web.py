"""`webp` and `avif` export tools: same options as `jpeg`, written with Pillow."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, features

from nightlab.tools.base import PhotoError, ToolContext
from nightlab.tools.export_common import (
    copy_metadata_with_exiftool,
    render,
    requirements_for,
    validate_options,
)


class _WebExport:
    name = ""
    format = ""
    extension = ""
    default_quality = 90
    #: longest side the format can store, in pixels
    max_dimension = 65535
    steps = frozenset({"export"})
    accepts = frozenset({"tiff", "jpeg"})

    @property
    def produces(self) -> str | None:
        return self.name

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return validate_options(options)

    def requirements_for(self, options: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
        return requirements_for(options)

    def _check_support(self) -> None:
        if not features.check(self.name):
            raise PhotoError(f"this Pillow build cannot write {self.format}")

    def _save_options(self) -> dict[str, Any]:
        return {}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        self._check_support()
        quality = int(ctx.options.get("quality", self.default_quality))
        rendered = render(input_path, ctx)
        image = rendered.image
        height, width = image.shape[:2]
        if max(height, width) > self.max_dimension:
            scale = self.max_dimension / max(height, width)
            size = (max(1, int(width * scale)), max(1, int(height * scale)))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            ctx.add_hint(
                f"{self.name}: reduced from {width}x{height} to {size[0]}x{size[1]} "
                f"(the format allows at most {self.max_dimension} px per side)"
            )
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        extra: dict[str, Any] = {}
        if rendered.exif is not None:
            extra["exif"] = rendered.exif
        if rendered.icc:
            extra["icc_profile"] = rendered.icc
        output = out_dir / f"{input_path.stem}.{self.extension}"
        Image.fromarray(rgb, "RGB").save(
            output, format=self.format, quality=quality, **self._save_options(), **extra
        )
        if ctx.options.get("metadata", "basic") == "exiftool":
            copy_metadata_with_exiftool(output, ctx)
        return output


class WebpExport(_WebExport):
    name = "webp"
    format = "WEBP"
    extension = "webp"
    default_quality = 90
    max_dimension = 16383

    def _save_options(self) -> dict[str, Any]:
        return {"method": 4}


class AvifExport(_WebExport):
    name = "avif"
    format = "AVIF"
    extension = "avif"
    default_quality = 75
    #: checked before the run (`requirements.py`), so a Pillow without AVIF fails early
    requires_pillow_features = ("avif",)

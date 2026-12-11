"""The quality of the file of a photo, to keep the best of near-identical copies (#5).

A copy of a photo can look sharper than the original: the artefacts of a JPEG raise the
sharpness that is measured on a preview, and a preview of a smaller picture is measured at
its own size. The file itself says more about which copy is the better one.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from nightlab.kinds import kind_of
from nightlab.tools.base import JudgeInput
from nightlab.tools.imageio import tiff_dimensions

#: How much of the original a file keeps: a RAW keeps everything the sensor saw, a TIFF is
#: lossless, a JPEG is compressed. A higher number is a better source.
KIND_RANK = {"raw": 3, "tiff": 2, "jpeg": 1, "webp": 0, "avif": 0}


@dataclass(frozen=True)
class SourceQuality:
    """The quality of the file of a photo: its kind, its resolution and its size."""

    kind: int = 0
    pixels: int = 0
    size: int = 0

    def key(self) -> tuple[float, float]:
        """The part of a ranking key that compares the sources: the kind first (a RAW before
        a JPEG), then the resolution (the bigger picture before the smaller one)."""
        return (-float(self.kind), -float(self.pixels))

    def scores(self) -> dict[str, float]:
        """The quality as scores, for the report."""
        return {
            "source_kind": float(self.kind),
            "source_pixels": float(self.pixels),
            "source_size": float(self.size),
        }


def source_quality(photo: JudgeInput) -> SourceQuality:
    """The quality of the file that nightlab will process for a photo.

    The resolution of a RAW is not read: it means reading the whole file, and the kind of
    the file decides between a RAW and a JPEG anyway.
    """
    path = photo.working_file
    kind = photo.kind or (kind_of(path) or "")
    return SourceQuality(
        kind=KIND_RANK.get(kind, 0),
        pixels=_pixels(path, kind),
        size=_size(path),
    )


def rank_key(
    quality: SourceQuality,
    scores: Mapping[str, float],
    keys: Sequence[str],
    prefer_source: bool = True,
    compare_size: bool = True,
) -> tuple[float, ...]:
    """The key that sorts the copies of a group from the best to the worst.

    The source of the photo comes first: a RAW before a JPEG and a bigger resolution before
    a smaller one. The size of the file decides as well when the photos are copies of one
    picture (at the same resolution a bigger file is a better compressed one), but not when
    they are different pictures of one moment (the size says more about the content then).

    The scores of the earlier judges decide between photos of the same quality. The
    sharpness is measured on a preview and the artefacts of a JPEG make a copy look sharper
    than the original, so the source has to come first (#5).
    """
    parts: list[float] = []
    if prefer_source:
        parts.extend(quality.key())
        if compare_size:
            parts.append(-float(quality.size))
    parts.extend(-float(scores.get(key, 0.0)) for key in keys)
    return tuple(parts)


def _pixels(path: Path, kind: str) -> int:
    """The number of pixels of the file, read from its header; 0 when it cannot be read."""
    try:
        if kind == "tiff":
            width, height = tiff_dimensions(path)
            return width * height
        if kind == "jpeg":
            with Image.open(path) as img:
                return img.width * img.height
    except Exception:  # a broken file must not fail the whole group
        return 0
    return 0


def _size(path: Path) -> int:
    """The size of the file in bytes; 0 when it cannot be read."""
    try:
        return path.stat().st_size
    except OSError:
        return 0

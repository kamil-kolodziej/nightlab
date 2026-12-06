"""File kinds by extension."""

from pathlib import Path

#: Kinds that may be imported from an input folder.
INPUT_KINDS: tuple[str, ...] = ("raw", "tiff", "jpeg")
#: Kinds that only exports produce; they are delivered but never imported.
OUTPUT_KINDS: tuple[str, ...] = ("webp", "avif")
KIND_PRIORITY: tuple[str, ...] = (*INPUT_KINDS, *OUTPUT_KINDS)

_EXTENSIONS: dict[str, tuple[str, ...]] = {
    "raw": (".arw", ".cr2", ".cr3", ".nef", ".nrw", ".raf", ".dng", ".orf", ".rw2", ".pef", ".srw"),
    "tiff": (".tif", ".tiff"),
    "jpeg": (".jpg", ".jpeg"),
    "webp": (".webp",),
    "avif": (".avif",),
}

_KIND_BY_EXT: dict[str, str] = {ext: kind for kind, exts in _EXTENSIONS.items() for ext in exts}


def kind_of(path: Path) -> str | None:
    """Return the kind for a path based on its extension, or None if unsupported."""
    return _KIND_BY_EXT.get(path.suffix.lower())

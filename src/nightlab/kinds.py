"""File kinds by extension."""

from pathlib import Path

KIND_PRIORITY: tuple[str, ...] = ("raw", "tiff", "jpeg")

_EXTENSIONS: dict[str, tuple[str, ...]] = {
    "raw": (".arw", ".cr2", ".cr3", ".nef", ".nrw", ".raf", ".dng", ".orf", ".rw2", ".pef", ".srw"),
    "tiff": (".tif", ".tiff"),
    "jpeg": (".jpg", ".jpeg"),
}

_KIND_BY_EXT: dict[str, str] = {ext: kind for kind, exts in _EXTENSIONS.items() for ext in exts}


def kind_of(path: Path) -> str | None:
    """Return the kind for a path based on its extension, or None if unsupported."""
    return _KIND_BY_EXT.get(path.suffix.lower())

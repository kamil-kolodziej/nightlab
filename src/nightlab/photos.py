"""Grouping of files into photos by stem."""

from dataclasses import dataclass, field
from pathlib import Path

from nightlab.kinds import INPUT_KINDS, KIND_PRIORITY, kind_of


@dataclass
class Photo:
    """All files of one photo (same stem) within a single folder."""

    stem: str
    files: dict[str, Path] = field(default_factory=dict)
    ambiguous: bool = False

    @property
    def kind(self) -> str:
        for kind in KIND_PRIORITY:
            if kind in self.files:
                return kind
        raise ValueError(f"photo {self.stem!r} has no files")

    @property
    def working_file(self) -> Path:
        return self.files[self.kind]

    @property
    def broken(self) -> bool:
        """True if the working file is a symlink whose target does not exist."""
        working = self.working_file
        return working.is_symlink() and not working.exists()


def delivery_key(stem: str) -> str:
    """The stem as compared with the names in the output folder: without regard to letter
    case, so `img_1.jpg` there is the delivery of photo `IMG_1`."""
    return stem.casefold()


def scan_folder(folder: Path) -> dict[str, Photo]:
    """Group supported files in `folder` (non-recursive) by stem, sorted by stem."""
    photos: dict[str, Photo] = {}
    if not folder.is_dir():
        return photos
    for path in sorted(folder.iterdir(), key=lambda p: p.name):
        if path.name.startswith("."):
            continue
        kind = kind_of(path)
        if kind is None:
            continue
        if path.is_dir():  # follows symlinks; broken links are not dirs
            continue
        photo = photos.setdefault(path.stem, Photo(path.stem))
        if kind in photo.files:
            photo.ambiguous = True
        else:
            photo.files[kind] = path
    return dict(sorted(photos.items()))


def supported_files(folder: Path) -> list[Path]:
    """Supported, non-hidden, non-directory entries of `folder` (non-recursive), sorted."""
    result = []
    for path in sorted(folder.iterdir(), key=lambda p: p.name):
        if path.name.startswith(".") or kind_of(path) not in INPUT_KINDS or path.is_dir():
            continue
        result.append(path)
    return result

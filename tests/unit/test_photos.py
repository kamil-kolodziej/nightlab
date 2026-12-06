import os
from pathlib import Path

import pytest

from nightlab.kinds import KIND_PRIORITY, kind_of
from nightlab.photos import scan_folder


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("a.ARW", "raw"),
        ("a.arw", "raw"),
        ("a.dng", "raw"),
        ("a.CR3", "raw"),
        ("a.JPEG", "jpeg"),
        ("a.jpg", "jpeg"),
        ("a.TIF", "tiff"),
        ("a.tiff", "tiff"),
        ("a.png", None),
        ("a", None),
        ("a.txt", None),
    ],
)
def test_kind_of(name: str, kind: str | None) -> None:
    assert kind_of(Path(name)) == kind


def test_priority() -> None:
    assert KIND_PRIORITY == ("raw", "tiff", "jpeg", "webp", "avif")


def test_scan_ignores_hidden_dirs_unsupported(tmp_path: Path) -> None:
    (tmp_path / "A.jpg").write_bytes(b"x")
    (tmp_path / ".hidden.jpg").write_bytes(b"x")
    (tmp_path / "notes.txt").write_bytes(b"x")
    (tmp_path / "_NIGHTLAB_README.txt").write_bytes(b"x")
    (tmp_path / "sub.jpg").mkdir()
    (tmp_path / ".tmp-xyz").mkdir()
    (tmp_path / ".tmp-xyz" / "B.jpg").write_bytes(b"x")
    photos = scan_folder(tmp_path)
    assert list(photos) == ["A"]


def test_scan_missing_folder_is_empty(tmp_path: Path) -> None:
    assert scan_folder(tmp_path / "nope") == {}


def test_grouping_and_working_file(tmp_path: Path) -> None:
    for name in ("A.ARW", "A.JPG", "B.JPG", "C.tif", "C.jpg"):
        (tmp_path / name).write_bytes(b"x")
    photos = scan_folder(tmp_path)
    assert list(photos) == ["A", "B", "C"]
    assert photos["A"].kind == "raw"
    assert photos["A"].working_file == tmp_path / "A.ARW"
    assert set(photos["A"].files) == {"raw", "jpeg"}
    assert photos["B"].kind == "jpeg"
    assert photos["C"].kind == "tiff"
    assert photos["C"].working_file == tmp_path / "C.tif"
    assert not any(p.ambiguous for p in photos.values())


def test_ambiguous_same_kind(tmp_path: Path) -> None:
    (tmp_path / "A.jpg").write_bytes(b"x")
    (tmp_path / "A.JPEG").write_bytes(b"y")
    photos = scan_folder(tmp_path)
    assert photos["A"].ambiguous


def test_case_sensitive_stems(tmp_path: Path) -> None:
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "A.jpg").write_bytes(b"x")
    assert set(scan_folder(tmp_path)) == {"a", "A"}


def test_symlinks_and_broken(tmp_path: Path) -> None:
    target = tmp_path / "outside"
    target.mkdir()
    (target / "real.dat").write_bytes(b"x")
    folder = tmp_path / "f"
    folder.mkdir()
    os.symlink(target / "real.dat", folder / "L.ARW")
    os.symlink(target / "missing", folder / "M.jpg")
    os.symlink(target, folder / "D.jpg")  # symlink to dir -> ignored
    photos = scan_folder(folder)
    assert set(photos) == {"L", "M"}
    assert photos["L"].kind == "raw"
    assert not photos["L"].broken
    assert photos["M"].broken


def test_broken_only_matters_for_working_file(tmp_path: Path) -> None:
    (tmp_path / "A.ARW").write_bytes(b"x")
    os.symlink(tmp_path / "gone.jpg", tmp_path / "A.JPG")
    photos = scan_folder(tmp_path)
    assert not photos["A"].broken
    (tmp_path / "A.ARW").unlink()
    os.symlink(tmp_path / "gone.arw", tmp_path / "A.ARW")
    assert scan_folder(tmp_path)["A"].broken

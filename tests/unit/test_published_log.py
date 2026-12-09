"""What nightlab published itself, so that only those files are ever cleaned up."""

import json
import os
from pathlib import Path

import pytest

from nightlab.published import PublishedLog


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    root = tmp_path / "job"
    (root / "03_develop").mkdir(parents=True)
    return root / "03_develop"


def log_at(folder: Path) -> PublishedLog:
    return PublishedLog(folder.parent / "published.json")


def test_a_recorded_file_is_owned_until_it_changes(folder: Path) -> None:
    published = log_at(folder)
    file = folder / "A.tif"
    file.write_bytes(b"made by nightlab")
    assert not published.owns(file)
    published.record(file)
    assert published.owns(file)
    file.write_bytes(b"the user saved something else")  # size and mtime change
    assert not published.owns(file)


def test_a_replaced_file_is_not_owned_even_with_the_same_name(folder: Path) -> None:
    published = log_at(folder)
    file = folder / "A.tif"
    file.write_bytes(b"12345")
    published.record(file)
    stat = os.stat(file)
    file.unlink()
    file.write_bytes(b"12345")  # same size
    os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))  # same time: only the inode differs
    if os.stat(file).st_ino != stat.st_ino:
        assert not published.owns(file)


def test_symlinks_and_missing_files_are_never_owned(folder: Path, tmp_path: Path) -> None:
    published = log_at(folder)
    target = tmp_path / "t.tif"
    target.write_bytes(b"x")
    link = folder / "A.tif"
    link.symlink_to(target)
    published.record(link)  # recording a link does nothing
    assert not published.owns(link) and not published.owns(folder / "none.tif")


def test_the_log_is_written_atomically_and_survives_a_reload(folder: Path) -> None:
    published = log_at(folder)
    file = folder / "A.tif"
    file.write_bytes(b"x")
    published.record(file)
    assert not (folder.parent / "published.json").exists()  # recording is in memory only
    published.save()
    path = folder.parent / "published.json"
    assert json.loads(path.read_text())["files"]["03_develop/A.tif"]["size"] == 1
    assert [p.name for p in folder.parent.iterdir() if p.name.startswith(".")] == []
    assert log_at(folder).owns(file)


def test_forgetting_removes_the_entry(folder: Path) -> None:
    published = log_at(folder)
    file = folder / "A.tif"
    file.write_bytes(b"x")
    published.record(file)
    published.forget(file)
    published.save()
    assert not log_at(folder).owns(file)


@pytest.mark.parametrize(
    "content",
    [b"not json", b"[]", b'{"files": []}', b'{"files": {"03_develop/A.tif": 5}}', b"{" * 5000],
)
def test_a_damaged_or_hostile_log_owns_nothing(folder: Path, content: bytes) -> None:
    file = folder / "A.tif"
    file.write_bytes(b"x")
    (folder.parent / "published.json").write_bytes(content)
    assert not log_at(folder).owns(file)


def test_a_symlinked_log_is_not_followed(folder: Path, tmp_path: Path) -> None:
    file = folder / "A.tif"
    file.write_bytes(b"x")
    other = log_at(folder)
    other.record(file)
    other.save()
    real = folder.parent / "published.json"
    moved = tmp_path / "elsewhere.json"
    real.rename(moved)
    real.symlink_to(moved)
    assert not log_at(folder).owns(file)


def test_a_log_that_cannot_be_written_only_means_no_cleanup(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    published = log_at(folder)
    file = folder / "A.tif"
    file.write_bytes(b"x")

    def broken(*args: object, **kwargs: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("nightlab.published.tempfile.mkstemp", broken)
    published.record(file)
    published.save()  # does not raise
    assert not (folder.parent / "published.json").exists()  # nothing half-written either
    assert [p.name for p in folder.parent.iterdir() if p.name.startswith(".")] == []


def test_saving_twice_without_changes_writes_once(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    published = log_at(folder)
    file = folder / "A.tif"
    file.write_bytes(b"x")
    published.record(file)
    writes = []
    real = os.replace
    monkeypatch.setattr(
        "nightlab.published.os.replace", lambda a, b: (writes.append(b), real(a, b))[1]
    )
    published.save()
    published.save()
    assert len(writes) == 1

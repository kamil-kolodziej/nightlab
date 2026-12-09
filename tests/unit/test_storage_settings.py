"""The `[storage]` table, the free-space guard and TIFF compression."""

import errno
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab import storage
from nightlab.config import PipelineConfig, parse_config
from nightlab.storage import DiskSpaceError, StorageSettings
from nightlab.tools.imageio import (
    read_icc_profile,
    read_image,
    use_tiff_compression,
    write_tiff16,
)
from tests.conftest import srgb_profile_bytes


def parse(table: object) -> PipelineConfig:
    return parse_config({"steps": {"import": "link", "deliver": "copy"}, "storage": table})


# -------------------------------------------------------------------------- config
def test_defaults() -> None:
    config = parse_config({"steps": {"import": "link", "deliver": "copy"}})
    assert config.storage == StorageSettings(
        keep_intermediates=False, clean_delivered=True, tiff_compression="deflate", min_free_gb=5.0
    )
    assert config.parse_errors == []


def test_all_keys_are_read() -> None:
    config = parse(
        {
            "keep_intermediates": True,
            "clean_delivered": False,
            "tiff_compression": "lzw",
            "min_free_gb": 12,
        }
    )
    assert config.parse_errors == []
    assert config.storage == StorageSettings(True, False, "lzw", 12.0)


@pytest.mark.parametrize(
    "table, message",
    [
        ({"nope": 1}, "unknown key 'nope'"),
        ({"keep_intermediates": "yes"}, "keep_intermediates must be true or false"),
        ({"clean_delivered": 1}, "clean_delivered must be true or false"),
        ({"tiff_compression": "zip"}, "tiff_compression must be"),
        ({"min_free_gb": -1}, "min_free_gb must be a number"),
        ({"min_free_gb": True}, "min_free_gb must be a number"),
        ({"min_free_gb": "5"}, "min_free_gb must be a number"),
        ({"min_free_gb": float("nan")}, "min_free_gb must be a number"),
        ("text", "[storage] must be a table"),
    ],
)
def test_invalid_tables(table: object, message: str) -> None:
    errors = parse(table).parse_errors
    assert any(message in e for e in errors), errors


def test_zero_min_free_switches_the_minimum_off() -> None:
    assert parse({"min_free_gb": 0}).parse_errors == []


# ---------------------------------------------------------------------- free space
def fake_free(monkeypatch: pytest.MonkeyPatch, gigabytes: float) -> None:
    monkeypatch.setattr(storage, "free_bytes", lambda path: int(gigabytes * 1e9))


def test_enough_space_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_free(monkeypatch, 50)
    storage.check_free_space(tmp_path, 5.0, 1_000_000)


def test_below_the_minimum_stops_with_a_clear_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_free(monkeypatch, 3.2)
    with pytest.raises(DiskSpaceError) as exc:
        storage.check_free_space(tmp_path, 5.0, 0)
    assert "not enough disk space: 3.2 GB free, need about 5.0 GB" in str(exc.value)


def test_below_the_estimated_need_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_free(monkeypatch, 6)
    with pytest.raises(DiskSpaceError) as exc:
        storage.check_free_space(tmp_path, 5.0, 8_000_000_000)
    assert "6.0 GB free, need about 13.0 GB" in str(exc.value)  # the minimum stays free


def test_the_minimum_is_kept_free_after_the_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_free(monkeypatch, 5.5)
    with pytest.raises(DiskSpaceError, match=r"need about 6\.5 GB"):
        storage.check_free_space(tmp_path, 5.0, 1_500_000_000)
    fake_free(monkeypatch, 6.6)
    storage.check_free_space(tmp_path, 5.0, 1_500_000_000)


def test_a_zero_minimum_still_checks_the_need(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_free(monkeypatch, 0.05)
    storage.check_free_space(tmp_path, 0.0, 1000)
    with pytest.raises(DiskSpaceError):
        storage.check_free_space(tmp_path, 0.0, 100_000_000)


def test_real_free_space_is_read_from_the_filesystem(tmp_path: Path) -> None:
    assert storage.free_bytes(tmp_path) > 0


def test_no_space_errors_are_recognised_through_the_exception_chain() -> None:
    full = OSError(errno.ENOSPC, "No space left on device")
    assert storage.is_out_of_space(full)
    assert storage.is_out_of_space(OSError(errno.EDQUOT, "Disk quota exceeded"))
    assert not storage.is_out_of_space(OSError(errno.EACCES, "denied"))
    assert not storage.is_out_of_space(ValueError("x"))
    try:
        try:
            raise full
        except OSError as inner:
            raise RuntimeError("write failed") from inner
    except RuntimeError as wrapped:
        assert storage.is_out_of_space(wrapped)


def test_the_estimate_of_a_write_follows_the_image_size(tmp_path: Path) -> None:
    path = tmp_path / "A.tif"
    write_tiff16(path, np.zeros((100, 200, 3), dtype=np.uint16))
    assert storage.estimate_write_bytes(path) == 100 * 200 * 6
    other = tmp_path / "A.ARW"
    other.write_bytes(b"x")
    assert storage.estimate_write_bytes(other) >= 100_000_000  # a RAW becomes a big TIFF
    assert storage.estimate_write_bytes(tmp_path / "missing.tif") >= 100_000_000


# ------------------------------------------------------------------ TIFF compression
def tag_values(path: Path) -> dict[int, int]:
    """Short/long values of the first IFD's entries (classic TIFF, little endian)."""
    data = path.read_bytes()
    assert data[:2] == b"II"
    (offset,) = struct.unpack_from("<I", data, 4)
    (count,) = struct.unpack_from("<H", data, offset)
    values = {}
    for i in range(count):
        tag, kind, _n, raw = struct.unpack_from("<HHII", data, offset + 2 + 12 * i)
        values[tag] = raw & 0xFFFF if kind == 3 else raw
    return values


def picture() -> np.ndarray:  # type: ignore[type-arg]
    y, x = np.mgrid[0:120, 0:160]
    base = ((x + y) * 40).astype(np.uint16)
    return np.stack([base, base // 2, base // 3], axis=-1)


@pytest.mark.parametrize("mode, code", [("deflate", 8), ("lzw", 5), ("none", 1)])
def test_tiff_compression_modes(tmp_path: Path, mode: str, code: int) -> None:
    path = tmp_path / "A.tif"
    with use_tiff_compression(mode):
        write_tiff16(path, picture(), srgb_profile_bytes())
    tags = tag_values(path)
    assert tags[259] == code
    if mode != "none":
        assert tags[317] == 2  # horizontal predictor
    assert np.array_equal(read_image(path), picture())
    assert read_icc_profile(path) == srgb_profile_bytes()


def test_deflate_is_the_default_and_smaller(tmp_path: Path) -> None:
    packed, plain = tmp_path / "packed.tif", tmp_path / "plain.tif"
    write_tiff16(packed, picture())
    with use_tiff_compression("none"):
        write_tiff16(plain, picture())
    assert tag_values(packed)[259] == 8
    assert packed.stat().st_size < plain.stat().st_size / 2


def test_the_mode_is_restored_after_the_block(tmp_path: Path) -> None:
    with use_tiff_compression("none"):
        pass
    path = tmp_path / "A.tif"
    write_tiff16(path, picture())
    assert tag_values(path)[259] == 8


def test_an_unknown_mode_is_refused() -> None:
    with pytest.raises(ValueError), use_tiff_compression("zip"):
        pass


# ------------------------------------------------------------- removing intermediates
def job_root(tmp_path: Path) -> Path:
    root = tmp_path / "job"
    root.mkdir()
    for name in ("03_develop", "04_local"):
        (root / name).mkdir()
    return root


def owned_log(root: Path, *files: Path) -> Any:
    from nightlab.published import PublishedLog

    published = PublishedLog(root / "published.json")
    for file in files:
        published.record(file)
    return published


def test_remove_intermediates_deletes_only_real_files_of_the_stem(tmp_path: Path) -> None:
    root = job_root(tmp_path)
    folder = root / "03_develop"
    for name in ("A.tif", "A.jpg", "AB.tif", "A.txt", ".A.tif"):
        (folder / name).write_bytes(b"x")
    (folder / "_rejected").mkdir()
    (folder / "_rejected" / "A.tif").write_bytes(b"rejected")
    everything = [*folder.glob("A*"), folder / ".A.tif", folder / "_rejected" / "A.tif"]
    published = owned_log(root, *everything)
    removed = storage.remove_intermediates([folder], "A", root, published)
    assert removed == 2
    assert sorted(p.name for p in folder.iterdir()) == [".A.tif", "A.txt", "AB.tif", "_rejected"]
    assert (folder / "_rejected" / "A.tif").read_bytes() == b"rejected"


def test_remove_intermediates_keeps_files_nightlab_did_not_write(tmp_path: Path) -> None:
    root = job_root(tmp_path)
    folder = root / "03_develop"
    (folder / "A.tif").write_bytes(b"made by nightlab")
    (folder / "A.jpg").write_bytes(b"restored by the user")
    published = owned_log(root, folder / "A.tif")
    assert storage.remove_intermediates([folder], "A", root, published) == 1
    assert [p.name for p in folder.iterdir()] == ["A.jpg"]
    (folder / "A.tif").write_bytes(b"again")
    assert storage.remove_intermediates([folder], "A", root, published) == 0  # forgotten


def test_remove_intermediates_never_follows_symlinks(tmp_path: Path) -> None:
    root = job_root(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious.tif").write_bytes(b"precious")
    (root / "03_develop" / "A.tif").symlink_to(outside / "precious.tif")
    (root / "03_develop" / "A.jpg").symlink_to(tmp_path / "missing.jpg")  # broken link
    published = owned_log(root, root / "03_develop" / "A.tif")
    assert storage.remove_intermediates([root / "03_develop"], "A", root, published) == 0
    assert (outside / "precious.tif").read_bytes() == b"precious"
    assert (root / "03_develop" / "A.tif").is_symlink()
    assert (root / "03_develop" / "A.jpg").is_symlink()


def test_remove_intermediates_skips_folders_that_are_links_or_outside(tmp_path: Path) -> None:
    root = job_root(tmp_path)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "A.tif").write_bytes(b"outside the job")
    (root / "04_local").rmdir()
    (root / "04_local").symlink_to(outside, target_is_directory=True)
    published = owned_log(root, outside / "A.tif")
    assert storage.remove_intermediates([root / "04_local"], "A", root, published) == 0
    assert storage.remove_intermediates([outside], "A", root, published) == 0
    assert (outside / "A.tif").read_bytes() == b"outside the job"


def test_remove_intermediates_ignores_a_directory_with_the_photos_name(tmp_path: Path) -> None:
    root = job_root(tmp_path)
    (root / "03_develop" / "A.tif").mkdir()
    (root / "03_develop" / "A.tif" / "inner.txt").write_bytes(b"x")
    published = owned_log(root)
    assert storage.remove_intermediates([root / "03_develop"], "A", root, published) == 0
    assert (root / "03_develop" / "A.tif" / "inner.txt").is_file()


def test_dangling_links_to_files_nightlab_deleted_are_removed(tmp_path: Path) -> None:
    root = job_root(tmp_path)
    folder = root / "04_local"
    gone = root / "03_develop" / "A.tif"  # was published and deleted
    (folder / "A.tif").symlink_to(gone)
    (folder / "AB.tif").symlink_to(root / "03_develop" / "AB.tif")  # another photo
    (folder / "A.jpg").symlink_to(tmp_path / "outside" / "A.jpg")  # points out of the job
    (root / "03_develop" / "B.tif").write_bytes(b"alive")
    (folder / "B.tif").symlink_to(root / "03_develop" / "B.tif")  # not dangling
    assert storage.remove_dangling_links([folder], "A", root, [gone]) == 1
    assert sorted(p.name for p in folder.iterdir()) == ["A.jpg", "AB.tif", "B.tif"]
    assert (root / "03_develop" / "B.tif").read_bytes() == b"alive"


def test_a_hand_made_dangling_link_is_not_removed(tmp_path: Path) -> None:
    root = job_root(tmp_path)
    folder = root / "04_local"
    deleted = root / "03_develop" / "A.tif"
    (folder / "A.tif").symlink_to(deleted)  # nightlab never wrote that file
    (folder / "A.jpg").symlink_to(root / "03_develop" / "other.jpg")
    assert storage.remove_dangling_links([folder], "A", root, [root / "03_develop" / "X.tif"]) == 0
    assert storage.remove_dangling_links([folder], "A", root, []) == 0
    assert sorted(p.name for p in folder.iterdir()) == ["A.jpg", "A.tif"]


def test_a_relative_link_to_a_deleted_file_is_recognised(tmp_path: Path) -> None:
    root = job_root(tmp_path)
    folder = root / "04_local"
    (folder / "A.tif").symlink_to("../03_develop/A.tif")
    assert storage.remove_dangling_links([folder], "A", root, [root / "03_develop" / "A.tif"]) == 1


def test_dangling_link_removal_skips_linked_folders(tmp_path: Path) -> None:
    root = job_root(tmp_path)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    gone = root / "03_develop" / "A.tif"
    (outside / "A.tif").symlink_to(gone)
    (root / "04_local").rmdir()
    (root / "04_local").symlink_to(outside, target_is_directory=True)
    assert storage.remove_dangling_links([root / "04_local"], "A", root, [gone]) == 0
    assert (outside / "A.tif").is_symlink()


def test_removed_files_are_reported_to_the_caller(tmp_path: Path) -> None:
    root = job_root(tmp_path)
    folder = root / "03_develop"
    (folder / "A.tif").write_bytes(b"x")
    published = owned_log(root, folder / "A.tif")
    gone: list[Path] = []
    assert storage.remove_intermediates([folder], "A", root, published, gone) == 1
    assert gone == [Path(os.path.realpath(folder)) / "A.tif"]


# ------------------------------------------------- deleting through a directory descriptor
def test_files_are_deleted_by_name_relative_to_the_opened_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = job_root(tmp_path)
    folder = root / "03_develop"
    (folder / "A.tif").write_bytes(b"x")
    published = owned_log(root, folder / "A.tif")
    calls: list[tuple[str, Any]] = []
    real = os.unlink

    def spy(path: Any, *args: Any, dir_fd: Any = None) -> None:
        calls.append((str(path), dir_fd))
        real(path, *args, dir_fd=dir_fd)

    monkeypatch.setattr("nightlab.storage.os.unlink", spy)
    assert storage.remove_intermediates([folder], "A", root, published) == 1
    assert calls and all(name == "A.tif" and fd is not None for name, fd in calls)


def test_the_folder_is_opened_without_following_a_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = job_root(tmp_path)
    folder = root / "03_develop"
    (folder / "A.tif").write_bytes(b"x")
    published = owned_log(root, folder / "A.tif")
    flags: list[int] = []
    real = os.open

    def spy(path: Any, flag: int, *args: Any, **kwargs: Any) -> int:
        flags.append(flag)
        return real(path, flag, *args, **kwargs)

    monkeypatch.setattr("nightlab.storage.os.open", spy)
    storage.remove_intermediates([folder], "A", root, published)
    folders = [f for f in flags if f & os.O_DIRECTORY]
    assert folders and all(f & os.O_NOFOLLOW for f in folders)


def test_a_folder_swapped_for_a_link_after_the_check_is_not_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = job_root(tmp_path)
    folder = root / "03_develop"
    (folder / "A.tif").write_bytes(b"x")
    published = owned_log(root, folder / "A.tif")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "A.tif").write_bytes(b"x")
    real = os.open
    swapped = []

    def swap_then_open(path: Any, flag: int, *args: Any, **kwargs: Any) -> int:
        if Path(path) == folder and not swapped:
            swapped.append(True)
            moved = folder.rename(root / "moved")  # the folder is replaced by a link
            folder.symlink_to(outside, target_is_directory=True)
            assert moved.exists()
        return real(path, flag, *args, **kwargs)

    monkeypatch.setattr("nightlab.storage.os.open", swap_then_open)
    assert storage.remove_intermediates([folder], "A", root, published) == 0
    assert (outside / "A.tif").read_bytes() == b"x"


def test_dangling_links_are_removed_through_the_folder_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = job_root(tmp_path)
    folder = root / "04_local"
    gone = root / "03_develop" / "A.tif"
    (folder / "A.tif").symlink_to(gone)
    calls: list[tuple[str, Any]] = []
    real = os.unlink
    monkeypatch.setattr(
        "nightlab.storage.os.unlink",
        lambda path, *a, dir_fd=None: (
            calls.append((str(path), dir_fd)),
            real(path, *a, dir_fd=dir_fd),
        )[1],
    )
    assert storage.remove_dangling_links([folder], "A", root, [gone]) == 1
    assert calls == [("A.tif", calls[0][1])] and calls[0][1] is not None


def test_keeping_intermediates_means_no_cleanup_on_delivery_unless_asked() -> None:
    assert parse({"keep_intermediates": True}).storage.clean_delivered is False
    assert parse({"keep_intermediates": True, "clean_delivered": True}).storage.clean_delivered
    assert parse({"keep_intermediates": False}).storage.clean_delivered is True
    assert parse({"clean_delivered": False}).storage.clean_delivered is False
    assert parse_config({"steps": {"import": "link", "deliver": "copy"}}).storage.clean_delivered

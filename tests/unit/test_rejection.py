"""The helpers that write and read the `_rejected/` state."""

import os
from pathlib import Path
from typing import Any

import pytest

from nightlab.rejection import publish_rejected


def test_publish_links_every_file_by_real_path(tmp_path: Path) -> None:
    step = tmp_path / "02_cull"
    step.mkdir()
    real = tmp_path / "photos"
    real.mkdir()
    (real / "A.ARW").write_bytes(b"raw")
    (real / "A.JPG").write_bytes(b"jpg")
    link = tmp_path / "alias.ARW"
    os.symlink(real / "A.ARW", link)
    publish_rejected(step, "A", [link, real / "A.JPG"])
    assert os.readlink(step / "_rejected" / "A.ARW") == str((real / "A.ARW").resolve())
    assert (step / "_rejected" / "A.JPG").read_bytes() == b"jpg"
    assert sorted(p.name for p in step.iterdir()) == ["_rejected"]  # no temporary leftovers


def test_failure_halfway_rolls_back_the_links_already_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    step = tmp_path / "02_cull"
    step.mkdir()
    (tmp_path / "A.ARW").write_bytes(b"raw")
    (tmp_path / "A.JPG").write_bytes(b"jpg")
    real_symlink = os.symlink
    calls: list[int] = []

    def flaky(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        calls.append(1)
        if len(calls) == 2:
            raise OSError("no space left")
        real_symlink(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "symlink", flaky)
    with pytest.raises(OSError, match="no space"):
        publish_rejected(step, "A", [tmp_path / "A.ARW", tmp_path / "A.JPG"])
    assert list((step / "_rejected").iterdir()) == []
    assert [p.name for p in step.iterdir()] == ["_rejected"]


def test_rollback_leaves_links_that_existed_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    step = tmp_path / "02_cull"
    (step / "_rejected").mkdir(parents=True)
    (tmp_path / "A.ARW").write_bytes(b"raw")
    (tmp_path / "A.JPG").write_bytes(b"jpg")
    os.symlink(tmp_path / "A.ARW", step / "_rejected" / "A.ARW")
    real_symlink = os.symlink
    seen: list[int] = []

    def flaky(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        seen.append(1)
        if len(seen) == 2:
            raise OSError("boom")
        real_symlink(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "symlink", flaky)
    with pytest.raises(OSError):
        publish_rejected(step, "A", [tmp_path / "A.ARW", tmp_path / "A.JPG"])
    assert [p.name for p in (step / "_rejected").iterdir()] == ["A.ARW"]

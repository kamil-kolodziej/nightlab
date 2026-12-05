import os
from pathlib import Path
from typing import Any

from nightlab.tools.deliver import CopyDeliver


def test_copies_content_preserves_extension(tmp_path: Path, ctx_factory: Any) -> None:
    src = tmp_path / "A.ARW"
    src.write_bytes(b"data")
    out_dir = tmp_path / "o"
    out_dir.mkdir()
    out = CopyDeliver().run(src, out_dir, ctx_factory())
    assert out.name == "A.ARW"
    assert out.read_bytes() == b"data"
    assert src.read_bytes() == b"data"


def test_follows_symlink_and_writes_real_file(tmp_path: Path, ctx_factory: Any) -> None:
    real = tmp_path / "real.dat"
    real.write_bytes(b"payload")
    link = tmp_path / "B.jpg"
    os.symlink(real, link)
    out_dir = tmp_path / "o"
    out_dir.mkdir()
    out = CopyDeliver().run(link, out_dir, ctx_factory())
    assert out.name == "B.jpg"
    assert not out.is_symlink()
    assert out.read_bytes() == b"payload"


def test_validate_options() -> None:
    assert CopyDeliver().validate_options({}) == []
    assert CopyDeliver().validate_options({"x": 1})

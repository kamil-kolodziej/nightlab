"""A file that nightlab writes is read back right after writing it (#10)."""

from pathlib import Path

import numpy as np
import pytest

from nightlab.tools import imageio
from nightlab.tools.base import CorruptOutputError
from nightlab.tools.imageio import read_back_problem, write_tiff16
from tests.fakes import BrokenWriter
from tests.unit.test_engine import do_run, folder, listing, make_job


def picture(height: int = 60, width: int = 80) -> np.ndarray:
    return (np.arange(height * width * 3).reshape(height, width, 3) * 7 % 65535).astype(np.uint16)


def test_a_written_tiff_can_be_read_back(tmp_path: Path) -> None:
    image = picture()
    path = tmp_path / "A.tif"
    write_tiff16(path, image)
    assert read_back_problem(path, image.shape[:2], image.dtype) == ""


def test_a_broken_file_is_detected(tmp_path: Path) -> None:
    image = picture()
    path = tmp_path / "A.tif"
    write_tiff16(path, image)
    data = bytearray(path.read_bytes())
    for index in range(len(data) // 2, len(data) // 2 + 40):  # the compressed strips
        data[index] ^= 0xFF
    path.write_bytes(bytes(data))
    assert "decoded" in read_back_problem(path, image.shape[:2], image.dtype)


def test_a_broken_file_is_written_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image = picture()
    path = tmp_path / "A.tif"
    problems = iter(["it cannot be decoded", ""])
    monkeypatch.setattr(imageio, "read_back_problem", lambda *a, **k: next(problems))
    write_tiff16(path, image)
    assert path.read_bytes()[:4] == b"II*\x00"  # the file was written


def test_a_file_that_stays_broken_fails_the_photo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = picture()
    path = tmp_path / "A.tif"
    written: list[int] = []
    monkeypatch.setattr(imageio, "read_back_problem", lambda *a, **k: "it cannot be decoded")
    monkeypatch.setattr(Path, "write_bytes", lambda self, data: written.append(len(data)))
    with pytest.raises(CorruptOutputError, match="cannot be read back"):
        write_tiff16(path, image)
    assert len(written) == imageio.WRITE_ATTEMPTS


def test_a_tool_is_run_again_when_its_file_is_broken(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.ARW"], develop="broken_writer")
    report = do_run(job, cfg)
    assert report.ok
    assert listing(folder(job, "develop")) == ["A.ARW"]
    assert BrokenWriter.calls == ["A", "A"]


def test_a_photo_fails_when_its_file_stays_broken(tmp_path: Path) -> None:
    job, _, cfg = make_job(
        tmp_path,
        ["A.ARW", "B.ARW"],
        "[options.broken_writer]\nfail_times = 5\n",
        develop="broken_writer",
    )
    report = do_run(job, cfg)
    assert not report.ok
    assert len(report.problems) == 2
    assert "cannot be read back" in report.problems[0].message
    assert BrokenWriter.calls == ["A", "A", "B", "B"]  # every photo gets a second try
    assert listing(folder(job, "develop")) == []

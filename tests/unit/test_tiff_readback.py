"""A written 16-bit TIFF is read back; an unreadable file is retried once, then fails."""

from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from nightlab.config import load_config, validate
from nightlab.engine import run
from nightlab.job import Job, create_job
from nightlab.registry import Registry
from nightlab.report import RunReport
from nightlab.tools.base import CorruptOutputError, ToolContext
from nightlab.tools.imageio import read_image, write_tiff16
from tests.fakes import make_registry
from tests.helpers import make_input, write_config
from tests.unit.test_engine import delivered

IMAGE = np.full((8, 10, 3), 40000, dtype=np.uint16)


@pytest.fixture
def damaged_writes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Make the first N `.tif` files written come out truncated; N is `damaged_writes[0]`
    (set it in the test); the rest of the list records every write."""
    state: list[int] = [0]
    original = Path.write_bytes

    def write_bytes(self: Path, data: Any) -> int:
        if self.suffix == ".tif":
            state.append(len(state))
            if len(state) - 1 <= state[0]:
                data = bytes(data)[:40]
        return original(self, data)

    monkeypatch.setattr(Path, "write_bytes", write_bytes)
    return state


def test_write_tiff16_rejects_a_file_that_does_not_read_back(
    tmp_path: Path, damaged_writes: list[int]
) -> None:
    damaged_writes[0] = 1
    with pytest.raises(CorruptOutputError):
        write_tiff16(tmp_path / "a.tif", IMAGE)


def test_write_tiff16_of_a_good_file_reads_back(tmp_path: Path) -> None:
    write_tiff16(tmp_path / "a.tif", IMAGE)
    assert read_image(tmp_path / "a.tif").shape == IMAGE.shape


class WritesTiff:
    """A tool that writes its output through `write_tiff16`, as the built-in ones do."""

    name = "writes_tiff"
    steps = frozenset({"local"})
    accepts = frozenset({"tiff", "jpeg"})
    produces = None
    allowed_options: frozenset[str] = frozenset()
    contexts: ClassVar[list[ToolContext]] = []

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return []

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        self.contexts.append(ctx)
        out = out_dir / f"{input_path.stem}.tif"
        write_tiff16(out, IMAGE)
        return out


def run_job(tmp_path: Path) -> tuple[Job, RunReport]:
    WritesTiff.contexts = []
    inp = make_input(tmp_path / "in", ["A.JPG"])
    cfg = write_config(tmp_path / "cfg.toml", local="writes_tiff")
    config = load_config(cfg)
    registry: Registry = make_registry(WritesTiff)
    validate(config, registry)
    job = create_job(tmp_path / "out", inp, cfg, config, registry)
    return job, run(job, config, registry)


def test_a_corrupt_write_is_retried_once_with_a_fresh_context(
    tmp_path: Path, damaged_writes: list[int]
) -> None:
    damaged_writes[0] = 1
    job, report = run_job(tmp_path)
    assert report.ok
    assert len(WritesTiff.contexts) == 2
    assert WritesTiff.contexts[0] is not WritesTiff.contexts[1]
    assert delivered(job) == ["A.tif"]


def test_a_second_corrupt_write_fails_the_photo(tmp_path: Path, damaged_writes: list[int]) -> None:
    damaged_writes[0] = 2
    job, report = run_job(tmp_path)
    assert [(p.step, p.photo) for p in report.problems] == [("local", "A")]
    assert "output TIFF unreadable after retry" in report.problems[0].message
    assert len(WritesTiff.contexts) == 2
    assert delivered(job) == []

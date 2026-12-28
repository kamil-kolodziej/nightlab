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
from nightlab.tools.base import CorruptOutputError, PhotoError, ToolContext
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
    #: what the tool does besides writing: "" (nothing), "tamper" (appends to its input in
    #: its first call), "report" (adds a hint, a score and applied data named after the
    #: attempt), "subdir" (leaves a folder in `out_dir`)
    extra: ClassVar[str] = ""

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return []

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        self.contexts.append(ctx)
        if self.extra == "tamper" and len(self.contexts) == 1:
            with input_path.open("ab") as handle:
                handle.write(b"tampered")
        if self.extra == "report":
            attempt = f"attempt {len(self.contexts)}"
            ctx.add_hint(attempt)
            ctx.add_score(attempt, 1.0)
            ctx.add_applied({attempt: True})
        if self.extra == "subdir":
            (out_dir / "junk").mkdir()
            (out_dir / "junk" / "x").write_bytes(b"x")
        out = out_dir / f"{input_path.stem}.tif"
        write_tiff16(out, IMAGE)
        return out


def run_job(tmp_path: Path, extra: str = "") -> tuple[Job, RunReport]:
    WritesTiff.contexts = []
    WritesTiff.extra = extra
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
    assert WritesTiff.contexts[0].options is not WritesTiff.contexts[1].options
    assert delivered(job) == ["A.tif"]


def test_a_second_corrupt_write_fails_the_photo(tmp_path: Path, damaged_writes: list[int]) -> None:
    damaged_writes[0] = 2
    job, report = run_job(tmp_path, "report")
    assert [(p.step, p.photo) for p in report.problems] == [("local", "A")]
    assert "output TIFF unreadable after retry" in report.problems[0].message
    assert len(WritesTiff.contexts) == 2
    assert delivered(job) == []
    assert (report.hints, report.scores, report.applied) == ([], {}, {})


def test_a_first_attempt_that_modified_its_input_still_fails_the_photo(
    tmp_path: Path, damaged_writes: list[int]
) -> None:
    damaged_writes[0] = 1
    job, report = run_job(tmp_path, "tamper")
    assert [(p.step, p.photo) for p in report.problems] == [("local", "A")]
    assert "modified its input" in report.problems[0].message
    assert len(WritesTiff.contexts) == 1
    assert delivered(job) == []


def test_hints_scores_and_applied_data_of_the_failed_attempt_are_dropped(
    tmp_path: Path, damaged_writes: list[int]
) -> None:
    damaged_writes[0] = 1
    _, report = run_job(tmp_path, "report")
    assert report.ok
    assert [h.text for h in report.hints] == ["attempt 2"]
    assert report.scores == {"A": {"attempt 2": 1.0}}
    assert report.applied == {"A": {"local": {"writes_tiff": {"attempt 2": True}}}}


def test_a_folder_left_by_the_failed_attempt_does_not_stop_the_retry(
    tmp_path: Path, damaged_writes: list[int]
) -> None:
    damaged_writes[0] = 1
    job, report = run_job(tmp_path, "subdir")
    assert report.ok
    assert delivered(job) == ["A.tif"]


def test_an_image_over_the_pixel_limit_is_not_reported_as_a_corrupt_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("nightlab.tools.imageio.MAX_PIXELS", 10)
    with pytest.raises(PhotoError, match="too large") as caught:
        write_tiff16(tmp_path / "a.tif", IMAGE)
    assert not isinstance(caught.value, CorruptOutputError)

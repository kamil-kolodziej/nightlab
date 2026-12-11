"""The progress of a run on the console."""

from typing import Any

import pytest

from nightlab import progress as progress_module
from nightlab.progress import Progress, format_duration


class FakeStream:
    """A stream that remembers what was written into it."""

    def __init__(self, tty: bool = True) -> None:
        self.text = ""
        self.tty = tty

    def write(self, data: str) -> int:
        self.text += data
        return len(data)

    def flush(self) -> None:
        """Nothing to flush."""

    def isatty(self) -> bool:
        return self.tty


class Clock:
    """A clock that only moves when the test says so."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr(progress_module.time, "monotonic", fake)
    return fake


def test_the_line_shows_the_step_the_photos_and_the_time(clock: Clock) -> None:
    stream = FakeStream()
    progress = Progress(stream)
    progress.set_steps(["cull", "develop"])
    progress.step_started("develop", 47)
    clock.now = 271.0
    progress.photo_done("develop", 12, 47)
    text = stream.text.replace("\r", "\n")
    assert "develop 12/47" in text
    assert "4:31" in text  # the time since the start of the run


def test_the_estimate_is_unknown_before_the_first_photo(clock: Clock) -> None:
    stream = FakeStream()
    progress = Progress(stream)
    progress.step_started("develop", 47)
    assert "eta --" in stream.text


def test_the_estimate_counts_the_photos_that_are_left(clock: Clock) -> None:
    stream = FakeStream()
    progress = Progress(stream)
    progress.set_steps(["develop"])
    progress.step_started("develop", 47)
    clock.now = 10.0
    progress.photo_done("develop", 1, 47)  # one photo took ten seconds
    clock.now = 20.0
    progress.photo_done("develop", 2, 47)
    assert "eta 7:30" in stream.text  # 45 photos left at ten seconds each


def test_the_estimate_counts_the_steps_that_are_left(clock: Clock) -> None:
    stream = FakeStream()
    progress = Progress(stream)
    progress.set_steps(["cull", "develop"])
    progress.step_started("cull", 4)
    clock.now = 10.0
    progress.photo_done("cull", 1, 4)  # the cull step: ten seconds per photo
    clock.now = 20.0
    progress.photo_done("cull", 2, 4)
    progress.step_started("develop", 2)
    clock.now = 50.0
    progress.photo_done("develop", 1, 2)  # the develop step: thirty seconds per photo
    # one photo left in the develop step, no step after it
    assert "eta 0:30" in stream.text


def test_the_judge_progress_is_shown(clock: Clock) -> None:
    stream = FakeStream()
    progress = Progress(stream)
    progress.step_started("cull", 47)
    progress.judge_progress("cull", "vlm_judge", 12, 47)
    assert "[vlm_judge 12/47]" in stream.text
    progress.judge_finished("cull")
    assert "[vlm_judge 12/47]" not in stream.text.split("\r")[-1]


def test_the_line_is_erased_before_a_warning_and_drawn_again(clock: Clock) -> None:
    stream = FakeStream()
    progress = Progress(stream)
    progress.step_started("develop", 47)
    progress.clear()
    assert stream.text.endswith("\r")
    progress.redraw()
    assert stream.text.endswith("develop 0/47  0:00  eta --")


def test_a_file_gets_lines_instead_of_a_line_that_is_rewritten(clock: Clock) -> None:
    stream = FakeStream(tty=False)
    progress = Progress(stream)
    progress.step_started("develop", 47)
    assert "\r" not in stream.text
    assert stream.text.endswith("\n")


def test_the_run_ends_with_a_newline(clock: Clock) -> None:
    stream = FakeStream()
    progress = Progress(stream)
    progress.step_started("develop", 47)
    progress.finish()
    assert stream.text.endswith("\n")


def test_nothing_is_written_when_the_progress_is_off(clock: Clock) -> None:
    stream = FakeStream()
    progress = Progress(stream, enabled=False)
    progress.step_started("develop", 47)
    progress.photo_done("develop", 1, 47)
    progress.finish()
    assert stream.text == ""


def test_the_duration_is_readable() -> None:
    assert format_duration(0) == "0:00"
    assert format_duration(59) == "0:59"
    assert format_duration(271) == "4:31"
    assert format_duration(3600) == "1:00:00"
    assert format_duration(3900) == "1:05:00"
    assert format_duration(-5) == "0:00"


def test_a_run_reports_the_progress_on_the_console(
    tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run of the command line shows the step and the number of the photos."""
    from nightlab.cli import main
    from tests.conftest import make_source_jpeg
    from tests.helpers import write_config

    source = tmp_path / "in"
    source.mkdir()
    for number in range(2):
        make_source_jpeg(
            source / f"{number}.JPG",
            orientation=1,
            size=(800, 600),
            textured=True,
            taken=f"2026:01:02 03:{number:02d}:05",
        )
    out = tmp_path / "out"
    config = write_config(tmp_path / "pipeline.toml")
    assert main(["run", "--input", str(source), "--output", str(out), "-c", str(config)]) == 0
    errors = capsys.readouterr().err
    assert "cull 0/2" in errors


def test_the_progress_can_be_switched_off(
    tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    from nightlab.cli import main
    from tests.conftest import make_source_jpeg
    from tests.helpers import write_config

    source = tmp_path / "in"
    source.mkdir()
    make_source_jpeg(source / "0.JPG", orientation=1, size=(800, 600), textured=True)
    out = tmp_path / "out"
    config = write_config(tmp_path / "pipeline.toml")
    args = ["run", "--input", str(source), "--output", str(out), "-c", str(config)]
    assert main([*args, "--no-progress"]) == 0
    assert "cull 0/1" not in capsys.readouterr().err


class Recorder:
    """A progress that remembers what it was told."""

    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []

    def set_steps(self, steps: Any) -> None:
        self.events.append(("steps", tuple(steps)))

    def step_started(self, step: str, total: int) -> None:
        self.events.append(("step", step, total))

    def photo_done(self, step: str, done: int, total: int) -> None:
        self.events.append(("done", step, done, total))

    def judge_progress(self, step: str, tool: str, judged: int, total: int) -> None:
        self.events.append(("judge", step, tool, judged, total))

    def judge_finished(self, step: str) -> None:
        self.events.append(("judgedone", step))

    def finish(self) -> None:
        self.events.append(("finish",))


def test_the_engine_tells_how_far_the_run_is(tmp_path: Any) -> None:
    from nightlab.config import load_config
    from nightlab.engine import run
    from nightlab.job import create_job
    from tests.fakes import make_registry
    from tests.helpers import make_input, write_config

    source = make_input(tmp_path / "in", ["A.ARW", "B.JPG"])
    config_path = write_config(tmp_path / "cfg.toml")
    config = load_config(config_path)
    registry = make_registry()
    job = create_job(tmp_path / "out", source, config_path, config, registry)
    recorder = Recorder()
    run(job, config, registry, progress=recorder)
    steps = [event for event in recorder.events if event[0] == "step"]
    assert ("step", "cull", 2) in steps
    assert ("step", "deliver", 2) in steps
    done = [event for event in recorder.events if event[0] == "done"]
    assert ("done", "deliver", 2, 2) in done
    # the count of the photos of a step never grows beyond the number of candidates
    for _step, done_count, total in (event[1:] for event in done):
        assert done_count <= total

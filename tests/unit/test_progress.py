"""The progress line: counting, the estimate and the output, with a fake clock."""

import io
import re
from pathlib import Path

from nightlab.config import load_config
from nightlab.engine import run
from nightlab.progress import Progress
from tests.fakes import make_registry
from tests.unit.test_engine import make_job

CLEAR = "\r\x1b[K"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class Stream(io.StringIO):
    def __init__(self, tty: bool) -> None:
        super().__init__()
        self.tty = tty

    def isatty(self) -> bool:
        return self.tty


STEPS6 = ("cull", "develop", "local", "style", "retouch", "export")


def make(tty: bool = True) -> tuple[Progress, Stream, Clock]:
    clock = Clock()
    stream = Stream(tty)
    return Progress(stream, clock=clock), stream, clock


def drawn(stream: Stream) -> list[str]:
    return [p for p in stream.getvalue().replace("\n", CLEAR).split(CLEAR) if p]


def photos(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{i}" for i in range(count)]


def test_eta_counts_every_photo_for_every_later_step() -> None:
    # 47 photos, 6 steps, 30 s per photo in every step: after the first photo the real
    # remaining time is (47 * 6 - 1) * 30 s = 8430 s = 2:20:30
    progress, stream, clock = make()
    progress.begin_step("cull", dict.fromkeys(STEPS6, 47))
    clock.advance(30)
    progress.photo_done("cull", "p0")
    assert drawn(stream)[-1] == "cull 1/47  00:30  eta 2:20:30"


def test_eta_in_the_second_step_uses_that_steps_speed() -> None:
    progress, stream, clock = make()
    counts = dict.fromkeys(STEPS6, 47)
    progress.begin_step("cull", counts)
    for stem in photos("p", 47):
        clock.advance(30)
        progress.photo_done("cull", stem)
    progress.begin_step("develop", {k: v for k, v in counts.items() if k != "cull"})
    for stem in photos("p", 10):
        clock.advance(30)
        progress.photo_done("develop", stem)
    # 57 photos done of 282, 30 s each: 225 * 30 s = 6750 s left
    assert drawn(stream)[-1] == "develop 10/47  28:30  eta 1:52:30"


def test_step_not_started_uses_the_speed_of_the_latest_measured_step() -> None:
    progress, stream, clock = make()
    progress.begin_step("cull", dict.fromkeys(STEPS6, 47))
    for stem in photos("p", 47):
        clock.advance(10)
        progress.photo_done("cull", stem)
    progress.begin_step("develop", dict.fromkeys(STEPS6[1:], 47))
    # nothing finished in develop yet: 5 steps of 47 photos at cull's 10 s
    assert drawn(stream)[-1] == "develop 0/47  07:50  eta 39:10"


def test_a_slow_step_after_a_fast_one_is_not_estimated_with_the_fast_speed() -> None:
    progress, stream, clock = make()
    progress.begin_step("cull", dict.fromkeys(STEPS6, 47))
    for stem in photos("p", 47):
        clock.advance(2)
        progress.photo_done("cull", stem)
    progress.begin_step("develop", dict.fromkeys(STEPS6[1:], 47))
    for stem in photos("p", 10):
        clock.advance(30)
        progress.photo_done("develop", stem)
    # 37 photos left in develop and 4 later steps of 47, all at develop's 30 s
    assert drawn(stream)[-1] == "develop 10/47  06:34  eta 1:52:30"


def test_no_estimate_before_a_photo_is_finished() -> None:
    progress, stream, _ = make()
    progress.begin_step("cull", {"cull": 5})
    assert drawn(stream)[-1] == "cull 0/5  00:00  eta --"


def test_a_photo_counts_once_and_other_steps_are_ignored() -> None:
    progress, stream, clock = make()
    progress.begin_step("cull", {"cull": 2})
    clock.advance(5)
    progress.photo_done("cull", "a")
    progress.photo_done("cull", "a")
    progress.photo_done("develop", "b")
    assert drawn(stream)[-1].startswith("cull 1/2")


def test_terminal_line_is_redrawn_in_place_and_cleared_at_the_end() -> None:
    progress, stream, clock = make()
    progress.begin_step("cull", {"cull": 2})
    clock.advance(2)
    progress.photo_done("cull", "a")
    assert stream.getvalue().startswith(CLEAR)
    assert "\n" not in stream.getvalue()
    progress.finish()
    assert stream.getvalue().endswith(CLEAR)
    written = stream.getvalue()
    progress.redraw()
    progress.photo_done("cull", "b")
    assert stream.getvalue() == written  # nothing after the end


def test_clear_and_redraw_keep_the_line_around_a_log_message() -> None:
    progress, stream, clock = make()
    progress.begin_step("cull", {"cull": 3})
    clock.advance(1)
    progress.photo_done("cull", "a")
    progress.clear()
    assert stream.getvalue().endswith(CLEAR)
    progress.redraw()
    assert drawn(stream)[-1].startswith("cull 1/3")


def test_without_a_terminal_a_plain_line_at_most_every_30_seconds() -> None:
    progress, stream, clock = make(tty=False)
    progress.begin_step("cull", {"cull": 100})
    for stem in photos("p", 100):
        clock.advance(1)
        progress.photo_done("cull", stem)
    lines = stream.getvalue().splitlines()
    assert len(lines) == 4  # at 0 s, 30 s, 60 s and 90 s
    assert "\r" not in stream.getvalue()
    assert lines[1].startswith("cull 30/100  00:30  eta ")
    progress.finish()
    assert len(stream.getvalue().splitlines()) == 4


def test_disabled_progress_writes_nothing() -> None:
    stream = Stream(True)
    progress = Progress(None)
    progress.begin_step("cull", {"cull": 1})
    progress.photo_done("cull", "a")
    progress.clear()
    progress.redraw()
    progress.finish()
    assert stream.getvalue() == ""


# ---------------------------------------------------------------- with the engine
def run_with_progress(job_cfg: tuple, progress: Progress) -> None:  # type: ignore[type-arg]
    job, _, cfg = job_cfg
    run(job, load_config(cfg), make_registry(), progress=progress)


def counters(stream: Stream) -> list[tuple[str, int, int]]:
    found = []
    for text in drawn(stream):
        match = re.match(r"(\w+) (\d+)/(\d+) ", text)
        assert match, text
        found.append((match[1], int(match[2]), int(match[3])))
    return found


def test_counter_reaches_the_total_when_a_tool_fails_a_photo(tmp_path: Path) -> None:
    progress, stream, _ = make()
    made = make_job(
        tmp_path,
        ["A.JPG", "B.JPG", "C.JPG"],
        extra='[options.boom]\nfail_id = "B"\n',
        local="boom",
    )
    run_with_progress(made, progress)
    local = [c for c in counters(stream) if c[0] == "local"]
    assert local[-1] == ("local", 3, 3)


def test_counter_reaches_the_total_with_rejected_and_failed_photos(tmp_path: Path) -> None:
    progress, stream, _ = make()
    made = make_job(tmp_path, ["P1.JPG", "P2.JPG", "P3.JPG", "P4.JPG"], cull="reject_odd")
    run_with_progress(made, progress)
    cull = [c for c in counters(stream) if c[0] == "cull"]
    assert cull[-1] == ("cull", 4, 4)
    # the two rejected photos are not counted in the later steps
    assert [c for c in counters(stream) if c[0] == "deliver"][-1] == ("deliver", 2, 2)


def test_a_resumed_run_counts_only_the_work_left(tmp_path: Path) -> None:
    made = make_job(
        tmp_path,
        ["A.JPG", "B.JPG", "C.JPG"],
        extra='[options.boom]\nfail_id = "B"\n',
        local="boom",
    )
    first, _, _ = make()
    run_with_progress(made, first)
    again, stream, _ = make()
    run_with_progress(made, again)
    assert counters(stream)[-1] == ("local", 1, 1)
    assert {c[0] for c in counters(stream)} == {"local"}

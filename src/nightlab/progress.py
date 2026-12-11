"""The progress of a run: the step, the photo number, the time and the estimate.

One line on the console, updated in place while the run works:

    develop 12/47  04:31  eta 12:10

The line is erased before a warning is written and drawn again afterwards, so the
warnings of the log do not break it. When the output is not a terminal (a file, a
pipe) the line is written now and then instead, so that the log of the run shows how
far it got.
"""

import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import IO, Protocol

#: In a terminal-less output the line is written at most this often.
LOG_INTERVAL_SECONDS = 30.0


def format_duration(seconds: float) -> str:
    """`4:31`, or `1:04:31` when it takes more than an hour."""
    total = int(max(seconds, 0))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


class ProgressReporter(Protocol):
    """What the engine and the batch runner tell about the progress of the run."""

    def set_steps(self, steps: Sequence[str]) -> None:
        """The steps of the run, in order (the estimate needs the steps that are left)."""

    def step_started(self, step: str, total: int) -> None:
        """The step begins; `total` photos are to be handled in it."""

    def photo_done(self, step: str, done: int, total: int) -> None:
        """A photo of the step has left it (published, rejected or failed)."""

    def judge_progress(self, step: str, tool: str, judged: int, total: int) -> None:
        """The judge `tool` has judged `judged` of the `total` photos of the step."""

    def judge_finished(self, step: str) -> None:
        """The judges of the step are done."""

    def finish(self) -> None:
        """The run is over."""


@dataclass
class _Pace:
    """How long a step takes per photo."""

    photos: int = 0
    seconds: float = 0.0

    @property
    def per_photo(self) -> float | None:
        if self.photos <= 0:
            return None
        return self.seconds / self.photos


class NullProgress:
    """A progress that shows nothing (a dry run, a test)."""

    def set_steps(self, steps: Sequence[str]) -> None:
        """Nothing to do."""

    def step_started(self, step: str, total: int) -> None:
        """Nothing to do."""

    def photo_done(self, step: str, done: int, total: int) -> None:
        """Nothing to do."""

    def judge_progress(self, step: str, tool: str, judged: int, total: int) -> None:
        """Nothing to do."""

    def judge_finished(self, step: str) -> None:
        """Nothing to do."""

    def finish(self) -> None:
        """Nothing to do."""


class Progress:
    """The progress of a run on the console."""

    def __init__(self, stream: IO[str] | None = None, enabled: bool = True) -> None:
        self._stream = stream if stream is not None else sys.stderr
        self._enabled = enabled
        self._steps: list[str] = []
        self._start = time.monotonic()
        self._step = ""
        self._total = 0
        self._done = 0
        self._judge: tuple[str, int, int] | None = None
        self._pace: dict[str, _Pace] = {}
        self._step_start = self._start
        self._step_photos = 0
        self._shown = False
        self._on_screen = False
        self._line = ""
        self._printed = ""
        self._printed_at = -LOG_INTERVAL_SECONDS

    # ------------------------------------------------------------------ events
    def set_steps(self, steps: Sequence[str]) -> None:
        """The steps of the run, in order."""
        self._steps = list(steps)

    def step_started(self, step: str, total: int) -> None:
        """The step begins; `total` photos are to be handled in it."""
        self._close_step()
        self._step = step
        self._total = total
        self._done = 0
        self._step_photos = 0
        self._step_start = time.monotonic()
        self._judge = None
        self._shown = True
        self._draw()

    def photo_done(self, step: str, done: int, total: int) -> None:
        """A photo of the step has left it."""
        if step != self._step:
            return
        self._done = done
        self._total = total
        self._step_photos = max(self._step_photos, done)
        self._draw()

    def judge_progress(self, step: str, tool: str, judged: int, total: int) -> None:
        """The judge `tool` has judged `judged` of the `total` photos of the step."""
        if step != self._step:
            return
        self._judge = (tool, judged, total)
        self._draw()

    def judge_finished(self, step: str) -> None:
        """The judges of the step are done."""
        if step != self._step or self._judge is None:
            return
        self._judge = None
        self._draw()

    def finish(self) -> None:
        """The run is over: the line is closed with a newline."""
        self._close_step()
        if not self._enabled:
            return
        if self._shown:
            self._draw()
            self._stream.write("\n")
            self._stream.flush()
        self._shown = False
        self._on_screen = False

    # ------------------------------------------------------------------ output
    def clear(self) -> None:
        """Erase the line (before something else is written to the terminal)."""
        if not self._enabled or not self._on_screen:
            return
        self._stream.write("\r" + " " * len(self._line) + "\r")
        self._stream.flush()
        self._on_screen = False

    def redraw(self) -> None:
        """Draw the line again (after something else was written to the terminal)."""
        if not self._enabled or not self._shown:
            return
        self._draw()

    def _draw(self) -> None:
        if not self._enabled:
            return
        text = self._text()
        if self._is_terminal():
            padding = " " * max(0, len(self._line) - len(text))
            self._stream.write("\r" + text + padding)
            self._stream.flush()
            self._line = text
            self._on_screen = True
            return
        now = time.monotonic()
        if text != self._printed and now - self._printed_at >= LOG_INTERVAL_SECONDS:
            self._stream.write(text + "\n")
            self._stream.flush()
            self._printed = text
            self._printed_at = now

    def _is_terminal(self) -> bool:
        try:
            return bool(self._stream.isatty())
        except (AttributeError, ValueError):  # a closed or exotic stream
            return False

    def _text(self) -> str:
        parts = [f"{self._step} {self._done}/{self._total}"]
        if self._judge is not None:
            tool, judged, total = self._judge
            parts.append(f"[{tool} {judged}/{total}]")
        parts.append(format_duration(time.monotonic() - self._start))
        eta = self._eta()
        parts.append(f"eta {format_duration(eta) if eta is not None else '--'}")
        return "  ".join(parts)

    # ---------------------------------------------------------------- estimate
    def _close_step(self) -> None:
        """Remember how long the step that just ended took per photo."""
        if not self._step:
            return
        pace = self._pace.setdefault(self._step, _Pace())
        pace.photos = max(pace.photos, self._step_photos)
        pace.seconds = max(pace.seconds, time.monotonic() - self._step_start)

    def _pace_of(self, step: str) -> float | None:
        """How long a photo of `step` takes on average (None if it is not known yet)."""
        if step == self._step:
            if self._step_photos <= 0:
                return None
            return (time.monotonic() - self._step_start) / self._step_photos
        pace = self._pace.get(step)
        return pace.per_photo if pace else None

    def _eta(self) -> float | None:
        """The estimate of the time to the end of the run (None if it is not known yet)."""
        pace = self._pace_of(self._step)
        if pace is None:
            return None
        eta = max(self._total - self._done, 0) * pace
        survivors = max(self._total - self._done, 1)
        for step in self._later_steps():
            later = self._pace_of(step)
            eta += survivors * (pace if later is None else later)
        return eta

    def _later_steps(self) -> list[str]:
        if self._step not in self._steps:
            return []
        return self._steps[self._steps.index(self._step) + 1 :]

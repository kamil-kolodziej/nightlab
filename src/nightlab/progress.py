"""The progress line of `nightlab run`: the step, the photo n of N, the elapsed time, an ETA.

The engine tells it which photos have to pass which steps (`begin_step`) and when a photo
has left the step (`photo_done`, whether it was finished, rejected or failed). On a terminal
the line is redrawn in place; otherwise a plain line is written at most every 30 seconds.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TextIO

CLEAR = "\r\x1b[K"
PLAIN_INTERVAL = 30.0  # seconds between lines when the output is not a terminal
REDRAW_INTERVAL = 0.5  # seconds between redraws on a terminal


@dataclass
class _StepTime:
    started: float
    finished: int = 0
    ended: float | None = None


def format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


class Progress:
    """Counts the photos that have left the current step and shows how far the run is.

    `stream` None switches it off. `clock` is injectable for tests.
    """

    def __init__(self, stream: TextIO | None, clock: Callable[[], float] = time.monotonic) -> None:
        self._stream = stream
        self._clock = clock
        self._tty = stream is not None and stream.isatty()
        self._start: float | None = None
        self._step: str | None = None
        self._counts: dict[str, int] = {}
        self._done: set[str] = set()
        self._times: dict[str, _StepTime] = {}
        self._line = ""  # the line on a terminal that is shown now ("" when none)
        self._last_output: float | None = None
        self._closed = False

    # ------------------------------------------------------------------- hooks
    def begin_step(self, step: str, counts: dict[str, int]) -> None:
        """A step starts. `counts` maps this step and every later step to the number of
        photos that still have to pass it (photos finished here still pass the later ones)."""
        if self._stream is None or self._closed:
            return
        now = self._clock()
        self._end_step(now)
        if self._start is None:
            self._start = now
        self._step = step
        self._counts = dict(counts)
        self._done = set()
        self._times[step] = _StepTime(now)
        self._show(now, force=True)

    def photo_done(self, step: str, stem: str) -> None:
        """The photo has left `step` (finished, rejected or failed); counted once."""
        if self._stream is None or self._closed or step != self._step or stem in self._done:
            return
        self._done.add(stem)
        self._times[step].finished += 1
        now = self._clock()
        self._show(now, force=len(self._done) >= self._counts.get(step, 0))

    def finish(self) -> None:
        """The run is over: remove the line; nothing is drawn afterwards."""
        self.clear()
        self._closed = True

    # ------------------------------------------------- for the log handler
    def clear(self) -> None:
        if self._tty and self._line and self._stream is not None:
            self._stream.write(CLEAR)
            self._stream.flush()

    def redraw(self) -> None:
        if self._tty and self._line and not self._closed and self._stream is not None:
            self._stream.write(CLEAR + self._line)
            self._stream.flush()

    # ----------------------------------------------------------------- output
    def _show(self, now: float, force: bool) -> None:
        assert self._stream is not None and self._step is not None
        text = self._text(now)
        if self._tty:
            recent = self._last_output is not None and now - self._last_output < REDRAW_INTERVAL
            if recent and not force:
                return
            self._line = text
            self._stream.write(CLEAR + text)
        else:
            if self._last_output is not None and now - self._last_output < PLAIN_INTERVAL:
                return
            self._stream.write(text + "\n")
        self._last_output = now
        self._stream.flush()

    def _text(self, now: float) -> str:
        assert self._start is not None and self._step is not None
        total = self._counts.get(self._step, 0)
        eta = self._eta(now)
        left = "--" if eta is None else format_duration(eta)
        elapsed = format_duration(now - self._start)
        return f"{self._step} {len(self._done)}/{total}  {elapsed}  eta {left}"

    # --------------------------------------------------------------- estimate
    def _end_step(self, now: float) -> None:
        if self._step is not None and self._times[self._step].ended is None:
            self._times[self._step].ended = now

    def _seconds_per_photo(self, step: str, now: float) -> float | None:
        """Measured on the photos finished in `step`; for a step with none, the speed of the
        latest step that has finished photos (the steps before it may be much faster)."""
        measured = self._times.get(step)
        if measured is None or not measured.finished:
            measured = next((t for t in reversed(self._times.values()) if t.finished), None)
        if measured is None:
            return None
        end = measured.ended if measured.ended is not None else now
        return (end - measured.started) / measured.finished

    def _eta(self, now: float) -> float | None:
        assert self._step is not None
        total = 0.0
        for step, count in self._counts.items():
            todo = count - len(self._done) if step == self._step else count
            if todo <= 0:
                continue
            rate = self._seconds_per_photo(step, now)
            if rate is None:
                return None
            total += todo * rate
        return total

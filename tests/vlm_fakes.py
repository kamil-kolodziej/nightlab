"""Fake VLM transports, servers and runtimes for tests (no model, no llama-server)."""

import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from nightlab import vlm
from nightlab.vlm import (
    VlmReport,
    VlmRuntime,
    VlmSettings,
    VlmTimeoutError,
    VlmTransportError,
)

Answer = str | dict[str, Any] | BaseException | Callable[[dict[str, Any]], Any]


class FakeTransport:
    """Returns canned answers (in order; the last one repeats). An answer is a JSON string,
    a dict (serialised), an exception (raised) or a function of the request payload."""

    def __init__(self, answers: Sequence[Answer] = ()) -> None:
        self.answers = list(answers)
        self.payloads: list[dict[str, Any]] = []
        self.timeouts: list[float] = []

    def chat(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        self.payloads.append(payload)
        self.timeouts.append(timeout)
        index = min(len(self.payloads) - 1, len(self.answers) - 1)
        answer = self.answers[index]
        if callable(answer):
            answer = answer(payload)
        if isinstance(answer, BaseException):
            raise answer
        content = answer if isinstance(answer, str) else json.dumps(answer)
        return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}

    def truncated(self, content: str) -> dict[str, Any]:
        return {"choices": [{"finish_reason": "length", "message": {"content": content}}]}


class TruncatingTransport(FakeTransport):
    def chat(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        self.payloads.append(payload)
        return self.truncated('{"a": ')


class FakeServer:
    """Stands in for the llama-server process: counts starts and stops."""

    def __init__(self, transport: FakeTransport, fail_start: str | None = None) -> None:
        self.transport = transport
        self.fail_start = fail_start
        self.starts = 0
        self.stops = 0

    def start(self) -> FakeTransport:
        self.starts += 1
        if self.fail_start:
            raise vlm.VlmStartError(self.fail_start)
        return self.transport

    def stop(self) -> None:
        self.stops += 1


def make_runtime(
    answers: Sequence[Answer] = (),
    cache_dir: Path | None = None,
    settings: VlmSettings | None = None,
    server: FakeServer | None = None,
) -> tuple[VlmRuntime, FakeTransport, FakeServer, VlmReport]:
    transport = FakeTransport(answers)
    fake = server or FakeServer(transport)
    report = VlmReport()
    runtime = VlmRuntime(
        settings or VlmSettings(),
        cache_dir=cache_dir,
        report=report,
        server_factory=lambda _settings: fake,
    )
    return runtime, fake.transport, fake, report


@contextmanager
def installed(
    answers: Sequence[Answer] = (),
    cache_dir: Path | None = None,
    settings: VlmSettings | None = None,
) -> Iterator[tuple[VlmRuntime, FakeTransport, VlmReport]]:
    """A fake runtime that is the active one while the block runs."""
    runtime, transport, _server, report = make_runtime(answers, cache_dir, settings)
    with vlm.use_runtime(runtime):
        yield runtime, transport, report
    runtime.close()


__all__ = [
    "FakeServer",
    "FakeTransport",
    "VlmTimeoutError",
    "VlmTransportError",
    "installed",
    "make_runtime",
]


# ------------------------------------------------------------------ fake VLM tools
SCORE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"score": {"type": "integer", "minimum": 1, "maximum": 10}},
    "required": ["score"],
    "additionalProperties": False,
}


class AskingJudge:
    """A single judge that asks the model for a score and keeps every photo."""

    name = "asking_judge"
    steps = frozenset({"cull"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = False
    uses_vlm = True

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return []

    def judge(self, photo: Any, ctx: Any) -> Any:
        from nightlab.tools.base import Verdict
        from nightlab.vlm import Prompt, VlmRequest

        answer = vlm.active_runtime().ask(
            VlmRequest(
                photo=photo.stem,
                tool=self.name,
                step=ctx.step,
                prompt=Prompt("asking", 1, "Score the photo."),
                user_text="score",
                images=[photo.stem.encode()],
                schema=SCORE_SCHEMA,
                schema_version=1,
                fallback="kept the photo",
            )
        )
        ctx.add_applied({"answer": answer})
        scores = {"vlm_score": float(answer["score"])} if answer else {}
        return Verdict(keep=True, scores=scores)


class AskingTool:
    """A processing tool that asks the model for a number and copies its input."""

    name = "asking_tool"
    steps = frozenset({"local"})
    accepts = frozenset({"tiff", "jpeg"})
    produces: str | None = None
    uses_vlm = True

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return []

    def run(self, input_path: Path, out_dir: Path, ctx: Any) -> Path:
        from nightlab.vlm import Prompt, VlmRequest

        answer = vlm.active_runtime().ask(
            VlmRequest(
                photo=ctx.photo_id,
                tool=self.name,
                step=ctx.step,
                prompt=Prompt("asking", 1, "Score the photo."),
                user_text="score",
                images=[input_path.read_bytes()],
                schema=SCORE_SCHEMA,
                schema_version=1,
                fallback="left the photo unchanged",
            )
        )
        ctx.add_applied({"answer": answer})
        out = out_dir / input_path.name
        out.write_bytes(input_path.read_bytes())
        return out

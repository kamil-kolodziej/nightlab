"""What a run records about the VLM: requests, cache hits and every retry and fallback."""

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass(frozen=True)
class VlmProblem:
    """One failed attempt or fallback. `fallback` is True when the tool gave up on the model
    for this photo and used something else (or skipped); False for a retry."""

    photo: str
    tool: str
    step: str
    attempt: int
    kind: str
    detail: str
    action: str
    fallback: bool = False


@dataclass
class VlmReport:
    model: str = ""
    external_server: bool = False
    server_started: str | None = None
    server_stopped: str | None = None
    requests: int = 0
    cache_hits: int = 0
    problems: list[VlmProblem] = field(default_factory=list)

    def fallbacks(self, step: str) -> int:
        """Number of fallbacks recorded for a step."""
        return sum(1 for p in self.problems if p.fallback and p.step == step)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "external_server": self.external_server,
            "server_started": self.server_started,
            "server_stopped": self.server_stopped,
            "requests": self.requests,
            "cache_hits": self.cache_hits,
            "problems": [asdict(p) for p in self.problems],
        }

"""Tool registry: discovery through entry points and lookup by (step, name)."""

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any

from nightlab.tools.base import is_import_tool, judge_problem, tool_type

ENTRY_POINT_GROUP = "nightlab.tools"

log = logging.getLogger(__name__)


class UnknownToolError(KeyError):
    """Raised when no tool with the given name exists for a step."""

    def __init__(self, step: str, name: str) -> None:
        super().__init__(f"unknown tool {name!r} for step {step!r}")
        self.step = step
        self.name_ = name

    def __str__(self) -> str:
        return str(self.args[0])


@dataclass(frozen=True)
class ToolInfo:
    name: str
    steps: tuple[str, ...]
    accepts: tuple[str, ...]
    produces: str | None
    #: `tool`, `judge` or `import`
    tool_type: str = "tool"
    #: judges only: evaluates the whole batch at once
    group: bool = False


class Registry:
    """Holds tool instances keyed by (step, name)."""

    def __init__(self, tools: Iterable[Any] = (), warnings: Iterable[str] = ()) -> None:
        self._by_key: dict[tuple[str, str], Any] = {}
        self._tools: list[Any] = []
        self.warnings: list[str] = list(warnings)
        for tool in tools:
            self.add(tool)

    def add(self, tool: Any) -> None:
        """Register a tool class or instance for each step it declares."""
        instance = tool() if isinstance(tool, type) else tool
        problem = judge_problem(instance)
        if problem:
            message = f"judge {instance.name!r} ignored: it {problem}"
            log.warning(message)
            self.warnings.append(message)
            return
        if any(type(existing) is type(instance) for existing in self._tools):
            return  # same class registered through several entry points
        self._tools.append(instance)
        for step in sorted(instance.steps):
            key = (step, instance.name)
            if key in self._by_key:
                message = (
                    f"tool name collision for step {step!r}, name {instance.name!r}: "
                    f"{type(self._by_key[key]).__name__} is kept, "
                    f"{type(instance).__name__} is ignored for this step"
                )
                log.warning(message)
                self.warnings.append(message)
                continue
            self._by_key[key] = instance

    @classmethod
    def from_entry_points(cls) -> "Registry":
        """Load all tools registered under the `nightlab.tools` entry point group."""
        registry = cls()
        for ep in sorted(entry_points(group=ENTRY_POINT_GROUP), key=lambda e: e.name):
            try:
                registry.add(ep.load())
            except Exception as exc:
                message = f"could not load tool plugin {ep.name!r}: {exc}"
                log.warning(message)
                registry.warnings.append(message)
        return registry

    def get(self, step: str, name: str) -> Any:
        try:
            return self._by_key[(step, name)]
        except KeyError:
            raise UnknownToolError(step, name) from None

    def has(self, step: str, name: str) -> bool:
        return (step, name) in self._by_key

    def available(self, step: str) -> list[str]:
        return sorted(name for (s, name) in self._by_key if s == step)

    def all(self) -> list[ToolInfo]:
        """All registered tools, sorted by name then steps."""
        infos = []
        for tool in self._tools:
            if is_import_tool(tool):
                accepts: tuple[str, ...] = ()
                produces = None
            else:
                accepts = tuple(sorted(tool.accepts))
                produces = getattr(tool, "produces", None)
            kind = tool_type(tool)
            infos.append(
                ToolInfo(
                    tool.name,
                    tuple(sorted(tool.steps)),
                    accepts,
                    produces,
                    kind,
                    kind == "judge" and bool(tool.group),
                )
            )
        return sorted(infos, key=lambda i: (i.name, i.steps))

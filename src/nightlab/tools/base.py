"""Tool protocols and the context passed to tools."""

import logging
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


class PhotoError(Exception):
    """Raise from a tool to fail the current photo with a clear message.

    The photo stays at its position, other photos continue and the run exits with 1.
    Any other exception is treated the same way.
    """


@dataclass
class ToolContext:
    """Per-photo information handed to a tool."""

    photo_id: str
    options: dict[str, Any] = field(default_factory=dict)
    input_kind: str = ""
    source_files: list[Path] = field(default_factory=list)
    logger: logging.Logger = field(default_factory=lambda: logging.getLogger("nightlab.tool"))


@runtime_checkable
class Tool(Protocol):
    """A processing tool for steps 2-9."""

    name: str
    steps: frozenset[str]
    accepts: frozenset[str]
    produces: str | None

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        """Return error messages for invalid options (empty list if valid)."""
        ...

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        """Write a new file into `out_dir` and return its path.

        Contract: never modify `input_path`; the returned file must be a regular file
        located directly inside `out_dir`. Returning any other path (for example the
        input itself) is an error for that photo and the file is left untouched.
        """
        ...


@runtime_checkable
class ImportTool(Protocol):
    """A tool for the import step."""

    name: str
    steps: frozenset[str]
    needs_input: bool

    def validate_options(self, options: dict[str, Any]) -> list[str]: ...

    def run_import(self, input_dir: Path, import_dir: Path, ctx: ToolContext) -> list[Path]:
        """Bring files from `input_dir` into `import_dir`; return created paths."""
        ...


def is_import_tool(tool: object) -> bool:
    return hasattr(tool, "run_import")


def check_unknown_options(options: dict[str, Any], allowed: Collection[str]) -> list[str]:
    """Helper: one error per option key not in `allowed`."""
    return [
        f"unknown option {key!r} (allowed: {', '.join(sorted(allowed)) or 'none'})"
        for key in options
        if key not in allowed
    ]


def umask_mode() -> int:
    """File mode for newly created user-facing files: 0o666 minus the process umask."""
    import os

    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask

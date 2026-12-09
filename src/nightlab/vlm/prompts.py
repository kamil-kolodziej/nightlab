"""Versioned prompts, shipped as package resources (English).

Each file in `prompt_files/` starts with the line `version: N`; the rest is the system prompt.
The version is part of the cache key, so editing a prompt means raising its version.
"""

from dataclasses import dataclass
from importlib.resources import files


@dataclass(frozen=True)
class Prompt:
    id: str
    version: int
    text: str


def load_prompt(name: str) -> Prompt:
    """The prompt `name` (a file `prompt_files/<name>.txt` of the package)."""
    raw = files("nightlab.vlm").joinpath("prompt_files", f"{name}.txt").read_text("utf-8")
    header, _, body = raw.partition("\n")
    key, _, number = header.partition(":")
    if key.strip() != "version" or not number.strip().isdigit():
        raise ValueError(f"prompt {name!r} must start with a line 'version: N'")
    return Prompt(name, int(number), body.strip())

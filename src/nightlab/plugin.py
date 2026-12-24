"""Public API for tool plugins.

Plugins should import from here only::

    from nightlab.plugin import Tool, Judge, ImportTool, ToolContext, PhotoError

There is no API version number: the API can change between releases, and changes are listed
in the CHANGELOG.

A tool or judge may declare what it needs: the attributes `requires_packages`,
`requires_programs` and `requires_models` (tuples of names), and optionally the method
`requirements_for(options)`, which returns a mapping with the same keys for needs that depend
on the tool's options. These are checked before a run.
"""

from nightlab.models import ModelSpec
from nightlab.preview import load_preview
from nightlab.tools.base import (
    GroupJudge,
    ImportTool,
    Judge,
    JudgeInput,
    PhotoError,
    SingleJudge,
    Tool,
    ToolContext,
    Verdict,
    check_unknown_options,
)

__all__ = [
    "GroupJudge",
    "ImportTool",
    "Judge",
    "JudgeInput",
    "ModelSpec",
    "PhotoError",
    "SingleJudge",
    "Tool",
    "ToolContext",
    "Verdict",
    "check_unknown_options",
    "load_preview",
]

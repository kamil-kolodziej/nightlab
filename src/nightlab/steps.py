"""Workflow steps, their order, folder names and categories."""

from typing import Final

STEPS: Final[tuple[str, ...]] = (
    "import",
    "cull",
    "develop",
    "local",
    "style",
    "retouch",
    "crop",
    "export",
    "deliver",
)

#: Steps 2-9, reconciled by the engine in order.
PROCESSING_STEPS: Final[tuple[str, ...]] = STEPS[1:]

#: Step folders inside `.nightlab/` (deliver writes to the output root instead).
STEP_FOLDERS: Final[dict[str, str]] = {
    step: f"{index:02d}_{step}" for index, step in enumerate(STEPS[:-1], start=1)
}

SELECTION_STEPS: Final[frozenset[str]] = frozenset({"cull"})
EDITING_STEPS: Final[frozenset[str]] = frozenset({"local", "style", "retouch", "crop"})

#: Name of the instruction file written into manual gate folders.
README_NAME: Final = "_NIGHTLAB_README.txt"


def step_index(step: str) -> int:
    """1-based position of a step in the workflow."""
    return STEPS.index(step) + 1


def previous_step(step: str) -> str:
    """The step whose folder feeds `step`."""
    return STEPS[STEPS.index(step) - 1]

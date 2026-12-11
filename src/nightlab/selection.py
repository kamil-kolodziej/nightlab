"""The decisions of the owner: which photos stay and which ones are rejected.

The decisions are made in the review page (`nightlab review`) and stored in
`<job>/.nightlab/selection.json`. The next run applies them in the selection step: a photo
the owner keeps is restored (it leaves the `_rejected/` folder and goes on through the
workflow), a photo the owner rejects is published in `_rejected/` like a judge would do.

The file is written by the review server and read by the engine; it holds nothing but the
name of the photo and the choice, so that no name of a photo ends up in the repository.
"""

import json
import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nightlab.tools.base import umask_mode

log = logging.getLogger(__name__)

#: Name of the file with the decisions (inside the `.nightlab` folder of the job).
SELECTION_FILE = "selection.json"
#: The owner keeps the photo.
KEEP = "keep"
#: The owner rejects the photo.
REJECT = "reject"
#: The choices the review page offers (an empty choice undoes a decision).
CHOICES = (KEEP, REJECT)
#: The name of the "tool" the owner is in the report.
OWNER = "owner"
#: Why a photo the owner rejected was rejected.
REASON = "the owner rejected it in the review"


@dataclass
class Selection:
    """The decisions of the owner, by photo."""

    path: Path
    decisions: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "Selection":
        """The decisions of the file (empty when there is none or it cannot be read)."""
        selection = cls(path)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return selection
        except OSError as exc:
            log.warning("the decisions in %s cannot be read (%s); they are ignored", path.name, exc)
            return selection
        try:
            data = json.loads(text)
        except ValueError as exc:
            log.warning(
                "the decisions in %s are not valid JSON (%s); they are ignored", path.name, exc
            )
            return selection
        photos = data.get("photos") if isinstance(data, dict) else None
        if not isinstance(photos, dict):
            return selection
        for stem, choice in photos.items():
            if isinstance(stem, str) and choice in CHOICES:
                selection.decisions[stem] = str(choice)
        return selection

    def save(self) -> None:
        """Write the decisions atomically."""
        data: dict[str, Any] = {"photos": dict(sorted(self.decisions.items()))}
        fd, tmp_name = tempfile.mkstemp(prefix=".selection-", dir=self.path.parent)
        try:
            os.fchmod(fd, umask_mode())
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
            os.replace(tmp_name, self.path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def set(self, stem: str, choice: str) -> None:
        """Remember what the owner decided about one photo.

        An empty choice undoes an earlier decision (the photo is decided by nightlab
        again).
        """
        if choice == "":
            self.decisions.pop(stem, None)
        elif choice in CHOICES:
            self.decisions[stem] = choice
        else:
            raise ValueError(f"unknown choice {choice!r}")

    def get(self, stem: str) -> str:
        """The decision about a photo ("" when there is none)."""
        return self.decisions.get(stem, "")

    def chosen(self, choice: str) -> list[str]:
        """The photos of one choice, sorted."""
        return sorted(stem for stem, value in self.decisions.items() if value == choice)

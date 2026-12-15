"""Built-in import tools: importing only some files, never overwriting."""

import logging
from pathlib import Path

import pytest

from nightlab.tools.base import ToolContext
from nightlab.tools.importers import CopyImport, LinkImport
from tests.helpers import make_input

TOOLS = {"link": LinkImport, "copy": CopyImport}


@pytest.mark.parametrize("name", sorted(TOOLS))
def test_only_the_named_files_are_imported(tmp_path: Path, name: str) -> None:
    tool = TOOLS[name]()
    assert tool.imports_selected is True
    inp = make_input(tmp_path / "in", ["A.JPG", "B.jpg", "B.ARW"])
    imp = tmp_path / "imp"
    imp.mkdir()
    created = tool.run_import(
        inp, imp, ToolContext(photo_id="", options={}), only={"B.jpg", "B.ARW"}
    )
    assert sorted(p.name for p in created) == ["B.ARW", "B.jpg"]
    assert sorted(p.name for p in imp.iterdir()) == ["B.ARW", "B.jpg"]


@pytest.mark.parametrize("name", sorted(TOOLS))
def test_an_existing_entry_is_never_overwritten(
    tmp_path: Path, name: str, caplog: pytest.LogCaptureFixture
) -> None:
    inp = make_input(tmp_path / "in", ["A.JPG", "B.JPG"])
    imp = tmp_path / "imp"
    imp.mkdir()
    (imp / "A.JPG").write_bytes(b"mine")
    with caplog.at_level(logging.WARNING):
        created = TOOLS[name]().run_import(inp, imp, ToolContext(photo_id="", options={}))
    assert (imp / "A.JPG").read_bytes() == b"mine"
    assert [p.name for p in created] == ["B.JPG"]
    assert "A.JPG" in caplog.text and "already exists" in caplog.text

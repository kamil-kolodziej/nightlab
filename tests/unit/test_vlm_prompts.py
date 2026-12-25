"""The prompts are versioned package resources."""

import re
from pathlib import Path

import pytest

from nightlab.vlm import load_prompt

NAMES = ["vlm_judge", "vlm_series", "vlm_edit", "vlm_local", "vlm_crop"]
README = (Path(__file__).resolve().parents[2] / "README.md").read_text()


@pytest.mark.parametrize("name", NAMES)
def test_prompt_is_loadable_and_versioned(name: str) -> None:
    prompt = load_prompt(name)
    assert prompt.id == name and prompt.version >= 1
    assert len(prompt.text) > 100 and not prompt.text.startswith("version")


@pytest.mark.parametrize("name", NAMES)
def test_readme_documents_the_prompt_version(name: str) -> None:
    prompt = load_prompt(name)
    assert re.search(rf"`{name}` \({prompt.version}\)", README), name


def test_unknown_prompt_is_an_error() -> None:
    with pytest.raises(FileNotFoundError):
        load_prompt("no_such_prompt")


def test_a_prompt_without_a_version_line_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nightlab.vlm import prompts

    class Fake:
        def joinpath(self, *parts: str) -> "Fake":
            return self

        def read_text(self, encoding: str) -> str:
            return "no version here\nbody"

    monkeypatch.setattr(prompts, "files", lambda package: Fake())
    with pytest.raises(ValueError, match="version"):
        load_prompt("x")


@pytest.mark.parametrize("name", NAMES)
def test_free_text_is_requested_in_english(name: str) -> None:
    assert "in English" in load_prompt(name).text

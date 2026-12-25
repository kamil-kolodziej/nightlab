"""The safety net for model text: only Latin script reaches the report."""

import pytest

from nightlab.vlm import latin_text


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("visibility in昏 light", "visibility in light"),
        ("in昏light", "in light"),
        ("sharp face, eyes open", "sharp face, eyes open"),
        ("café — naïve “quote”", "café — naïve “quote”"),
        ("  two \n lines\t here ", "two lines here"),
        ("текст и 日本語", ""),
        ("a\x00b\x1b[31mc", "a b [31mc"),
    ],
)
def test_latin_text(raw: str, clean: str) -> None:
    assert latin_text(raw) == clean

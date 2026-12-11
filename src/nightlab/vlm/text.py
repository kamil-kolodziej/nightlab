"""The free text of the model's answers: only English is kept.

A model sometimes slips into another language (a Chinese word in an English
rationale, for example). The prompt asks for English; this module is the safety
net: the characters that do not belong to a Latin text are removed and the
change is reported, so the report shows that the model wrote something else.
"""

import unicodedata
from typing import Any

#: Punctuation that a model uses often and that is not ASCII (written as escapes, because
#: some of the characters look like ASCII ones): en dash, em dash, single and double
#: quotes, ellipsis, angle quotes, degree sign, middle dot, multiplication sign, division
#: sign, plus-minus, less than and greater than.
TYPOGRAPHY = (
    "\u2013\u2014\u2018\u2019\u201c\u201d\u2026"
    "\u2039\u203a\u00ab\u00bb\u00b0\u00b7\u00d7\u00f7\u00b1\u2264\u2265"
)


def is_latin(char: str) -> bool:
    """True if the character belongs to a Latin text."""
    if char.isascii():
        return True
    if char in TYPOGRAPHY:
        return True
    if unicodedata.category(char) == "Mn":  # a combining mark (an accent)
        return True
    return unicodedata.name(char, "").startswith("LATIN")


def foreign_characters(text: str) -> str:
    """The characters of the text that do not belong to a Latin text."""
    return "".join(char for char in text if not is_latin(char))


def clean_text(text: str) -> tuple[str, bool]:
    """The text without the characters that are not English; (text, something was removed).

    The whitespace of the text is collapsed, so that a word cut in half by a
    removed character does not leave two spaces behind.
    """
    if not foreign_characters(text):
        return text, False
    kept = "".join(char for char in text if is_latin(char))
    return " ".join(kept.split()), True


def clean_answer(answer: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The answer without the characters that are not English.

    Returns the cleaned answer and the names of the fields that were changed
    (`reason`, `issues[1]`, ...), so that the report can show them.
    """
    changed: list[str] = []

    def walk(value: Any, path: str) -> Any:
        if isinstance(value, str):
            cleaned, removed = clean_text(value)
            if removed:
                changed.append(path)
            return cleaned
        if isinstance(value, list):
            return [walk(item, f"{path}[{index}]") for index, item in enumerate(value)]
        if isinstance(value, dict):
            return {
                str(key): walk(item, f"{path}.{key}" if path else str(key))
                for key, item in value.items()
            }
        return value

    cleaned: dict[str, Any] = walk(answer, "")
    return cleaned, changed

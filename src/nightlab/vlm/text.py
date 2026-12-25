"""Safety net for free text from the model: prompts ask for English, this enforces Latin script."""

import unicodedata

_PUNCTUATION = range(0x2000, 0x2070)  # general punctuation: dashes, curly quotes, ellipsis


def latin_text(text: str) -> str:
    """`text` (NFC) with characters outside Latin script (printable ASCII, Latin-1 and Latin
    Extended-A/B letters, general punctuation) replaced by spaces, invisible marks and format
    characters removed, whitespace collapsed."""
    out = []
    for c in unicodedata.normalize("NFC", text):
        if (c.isprintable() and (ord(c) < 0x250 or ord(c) in _PUNCTUATION)) or c.isspace():
            out.append(c)
        elif unicodedata.category(c) not in ("Mn", "Cf"):
            out.append(" ")
    return " ".join("".join(out).split())

"""Safety net for free text from the model: prompts ask for English, this enforces Latin script."""

_PUNCTUATION = range(0x2000, 0x2070)  # general punctuation: dashes, curly quotes, ellipsis


def latin_text(text: str) -> str:
    """`text` with characters outside Latin script (printable ASCII, Latin-1 and Latin
    Extended-A/B letters, general punctuation) replaced by spaces, whitespace collapsed."""
    kept = "".join(
        c
        if (c.isprintable() and (ord(c) < 0x250 or ord(c) in _PUNCTUATION)) or c.isspace()
        else " "
        for c in text
    )
    return " ".join(kept.split())

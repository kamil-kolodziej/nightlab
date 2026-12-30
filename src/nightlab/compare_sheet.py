"""Drawing the sheets of `nightlab compare` with Pillow: two panels side by side, a picture and
text lines each, under a header."""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nightlab.compare_text import Line, clip
from nightlab.preview import Bgr8
from nightlab.report import escape_control

PICTURE_HEIGHT = 1100
PICTURE_WIDTH = 1760
#: the long side an image is reduced to while it is loaded
PICTURE_SIDE = PICTURE_WIDTH
TEXT_WIDTH = 1100  # the narrowest panel, so that the text fits
PAD = 24
MAX_LINES = 40
BACKGROUND = (24, 24, 24)
DARK = (12, 12, 12)
COLOURS = {
    "normal": (235, 235, 235),
    "dim": (160, 160, 160),
    "accent": (255, 196, 80),
    "bad": (255, 110, 110),
}
SIZES = {"normal": 25, "dim": 21, "accent": 25, "bad": 25}
TITLE_SIZE = 34
HEAD_SIZE = 30

Font = ImageFont.FreeTypeFont | ImageFont.ImageFont
#: text, colour, font, line height
Row = tuple[str, tuple[int, int, int], Font, int]


@dataclass(frozen=True)
class Panel:
    title: str
    picture: Image.Image | None  # None: a grey panel
    lines: Sequence[Line]
    message: str = ""  # written on the grey panel


def picture_of(image: Bgr8, dimmed: bool = False) -> Image.Image:
    """An 8-bit BGR array as a picture of sheet size."""
    picture = Image.fromarray(np.ascontiguousarray(image[:, :, ::-1]))
    picture.thumbnail((PICTURE_WIDTH, PICTURE_HEIGHT), Image.Resampling.LANCZOS)
    return picture.point(lambda value: value // 3) if dimmed else picture


def brightness(image: Bgr8) -> tuple[float, float, float]:
    """Mean brightness (of 255) and the shares of blown and of black pixels."""
    long_side = max(image.shape[:2])
    if long_side > 1000:
        size = tuple(max(1, round(side * 1000 / long_side)) for side in image.shape[1::-1])
        image = cv2.resize(image, (size[0], size[1]), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(grey.mean()), float((grey >= 250).mean()), float((grey <= 5).mean())


def _font(size: int) -> Font:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: Font, width: int) -> list[str]:
    """`text` in lines at most `width` pixels wide; a word longer than a line is broken."""
    lines: list[str] = []
    line = ""
    for word in text.split():
        joined = f"{line} {word}" if line else word
        if draw.textlength(joined, font=font) <= width:
            line = joined
            continue
        if line:
            lines.append(line)
        line = ""
        for char in word:
            if line and draw.textlength(line + char, font=font) > width:
                lines.append(line)
                line = ""
            line += char
    return [*lines, line] if line else lines


def _rows(lines: Sequence[Line], width: int, first_size: int | None = None) -> list[Row]:
    """The drawn rows of `lines`, at most `MAX_LINES` (the last one then "...")."""
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    rows: list[Row] = []
    for index, (text, style) in enumerate(lines):
        size = first_size if first_size and index == 0 else SIZES[style]
        font = _font(size)
        # escaped here: a name that is not UTF-8 cannot be drawn
        for part in _wrap(draw, clip(escape_control(" ".join(text.split()))), font, width):
            rows.append((part, COLOURS[style], font, size + 10))
            if len(rows) > MAX_LINES:
                return [*rows[: MAX_LINES - 1], ("...", COLOURS["dim"], font, size + 10)]
    return rows


def _write(draw: ImageDraw.ImageDraw, rows: Sequence[Row], y: int) -> None:
    for text, colour, font, height in rows:
        draw.text((PAD, y), text, font=font, fill=colour)
        y += height


def _panel(panel: Panel) -> Image.Image:
    picture = panel.picture
    if picture is None:
        picture = Image.new("RGB", (PICTURE_HEIGHT * 3 // 2, PICTURE_HEIGHT), (60, 60, 60))
        draw = ImageDraw.Draw(picture)
        font = _font(SIZES["normal"])
        message = _wrap(draw, clip(escape_control(panel.message)), font, picture.width - 2 * PAD)
        _write(draw, [(part, COLOURS["bad"], font, 35) for part in message[:MAX_LINES]], PAD)
    width = max(picture.width, TEXT_WIDTH) + 2 * PAD
    rows = _rows(panel.lines, width - 2 * PAD)
    top = PAD + HEAD_SIZE + 14
    height = top + PICTURE_HEIGHT + PAD + sum(row[3] for row in rows) + PAD
    canvas = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text((PAD, PAD), panel.title, font=_font(HEAD_SIZE), fill=COLOURS["normal"])
    below = (PICTURE_HEIGHT - picture.height) // 2
    canvas.paste(picture, ((width - picture.width) // 2, top + below))
    _write(draw, rows, top + PICTURE_HEIGHT + PAD)
    return canvas


def compose(title: Line, left: Panel, right: Panel) -> Image.Image:
    before, after = _panel(left), _panel(right)
    width = before.width + PAD + after.width
    header = _rows([title], width - 2 * PAD, first_size=TITLE_SIZE)
    head = PAD + sum(row[3] for row in header)
    canvas = Image.new("RGB", (width, head + max(before.height, after.height)), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, width, head), fill=DARK)
    draw.rectangle((before.width, head, before.width + PAD - 1, canvas.height), fill=DARK)
    _write(draw, header, PAD)
    canvas.paste(before, (0, head))
    canvas.paste(after, (before.width + PAD, head))
    return canvas

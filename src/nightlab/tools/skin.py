"""Skin guard: keeps skin tones natural when an edit changes colour.

Faces are detected (YuNet) on a reduced copy of the image. For each face the colour of the
skin is measured in a central part of the face box: the median a and b of the OkLab values of
skin-like pixels, expressed as a hue angle and a chroma (OkLCh). The edit is rendered at that
size with decreasing strength (temperature, saturation and vibrance are scaled) until the skin
is acceptable. No model question is involved.

What acceptable means (`skin_ok`), in OkLCh, conservative on purpose:

- natural range: hue 20-80 degrees and chroma up to 0.13. Typical skin in sRGB photographs
  (pale, tanned, dark, rosy) lies at hue 30-76 and chroma 0.05-0.115; "orange skin" is chroma
  above 0.13 at hue 50-65.
- the edit may raise the skin's chroma by at most 0.015 (about 15 % of a typical value) and
  pull its hue towards orange (57 degrees) by at most 4 degrees. A white balance warming moves
  yellowish skin down in hue and pinkish skin up, both towards 57, and always adds chroma.
- skin that already lay outside the natural range (warm artificial light, red stage light)
  may not get worse: it may not move further out of the range, and any other move away from
  orange is fine.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from nightlab import faces
from nightlab.tools.adjust import AdjustParams, _to_oklab, adjust_image
from nightlab.tools.base import ToolContext
from nightlab.tools.colour import srgb_decode

F32 = NDArray[Any]

#: Strengths tried, from the full edit down to none.
SCALES = (1.0, 0.75, 0.5, 0.25, 0.0)
#: Reduced size the guard works at.
DETECT_SIDE = 1024
MAX_FACES = 5
#: Faces narrower than this share of the image width are ignored.
MIN_FACE_FRACTION = 0.03
#: Part of the face box that is measured (relative to the box): across and down.
CENTRE_X = (0.25, 0.75)
CENTRE_Y = (0.35, 0.8)
MIN_PIXELS = 30
#: Pixels that count as skin: not too dark or bright, a little colourful, a skin hue.
SKIN_LIGHTNESS = (0.2, 0.95)
SKIN_MIN_CHROMA = 0.02
SKIN_HUES = (10.0, 100.0)
#: At least this share of the measured region must look like skin.
SKIN_MIN_SHARE = 0.3

NATURAL_HUES = (20.0, 80.0)
MAX_CHROMA = 0.13
MAX_CHROMA_GAIN = 0.015
ORANGE_HUE = 57.0
MAX_ORANGE_SHIFT = 4.0
#: Slack for "does not get worse" of skin that already lies outside the natural range.
TOLERANCE_HUE = 1.0
TOLERANCE_CHROMA = 0.003


@dataclass(frozen=True)
class Skin:
    """The colour of skin: OkLCh hue angle in degrees and chroma."""

    hue: float
    chroma: float

    def as_dict(self) -> dict[str, float]:
        return {"hue": round(self.hue, 1), "chroma": round(self.chroma, 4)}


def _centre(face: faces.Face, height: int, width: int) -> tuple[slice, slice] | None:
    """The part of `face` that is measured, within an image of that size (None if empty)."""
    left = max(0, round(face.x + CENTRE_X[0] * face.w))
    right = min(width, round(face.x + CENTRE_X[1] * face.w))
    top = max(0, round(face.y + CENTRE_Y[0] * face.h))
    bottom = min(height, round(face.y + CENTRE_Y[1] * face.h))
    if right <= left or bottom <= top:
        return None
    return slice(top, bottom), slice(left, right)


def measure(image: F32, face: faces.Face) -> Skin | None:
    """The skin colour in the centre of `face` (BGR float image, sRGB-encoded), or None if
    the region is too small or does not look like skin."""
    window = _centre(face, image.shape[0], image.shape[1])
    if window is None:
        return None
    region = image[window].reshape(-1, 3)
    if region.shape[0] < MIN_PIXELS:
        return None
    lab = _to_oklab(srgb_decode(region[:, ::-1]))
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    keep = (
        (lab[:, 0] >= SKIN_LIGHTNESS[0])
        & (lab[:, 0] <= SKIN_LIGHTNESS[1])
        & (chroma >= SKIN_MIN_CHROMA)
        & (hue >= SKIN_HUES[0])
        & (hue <= SKIN_HUES[1])
    )
    if keep.sum() < max(MIN_PIXELS, SKIN_MIN_SHARE * region.shape[0]):
        return None
    a, b = float(np.median(lab[keep, 1])), float(np.median(lab[keep, 2]))
    return Skin(math.degrees(math.atan2(b, a)) % 360.0, math.hypot(a, b))


def _closeness(hue: float) -> float:
    """Distance of `hue` from orange, in degrees."""
    return abs(hue - ORANGE_HUE)


def _natural(skin: Skin) -> bool:
    return NATURAL_HUES[0] <= skin.hue <= NATURAL_HUES[1] and skin.chroma <= MAX_CHROMA


def skin_ok(before: Skin, after: Skin) -> bool:
    """Is `after` an acceptable result of an edit of skin that was `before`?"""
    chroma_gain = after.chroma - before.chroma
    shift = _closeness(before.hue) - _closeness(after.hue)  # positive: moved towards orange
    if chroma_gain > MAX_CHROMA_GAIN:
        return False
    # a move towards orange only hurts when it makes things worse: skin that is already at or
    # below orange, or a result outside the natural range. Correcting a yellow cast (75 -> 60
    # degrees) inside the natural range is fine.
    if shift > MAX_ORANGE_SHIFT and (before.hue <= ORANGE_HUE or not _natural(after)):
        return False
    if _natural(after):
        return True
    # outside the natural range (it was already, or the edit took it there): only if it did
    # not get worse, that is no further out of the range on either side
    low = min(NATURAL_HUES[0], before.hue) - TOLERANCE_HUE
    high = max(NATURAL_HUES[1], before.hue) + TOLERANCE_HUE
    return chroma_gain <= TOLERANCE_CHROMA and shift <= TOLERANCE_HUE and low <= after.hue <= high


@dataclass(frozen=True)
class GuardResult:
    """The strength the guard settled on and the skin colours it measured."""

    scale: float
    faces: int
    #: the skin as it was in the original image
    before: list[Skin]
    #: the skin with the tone edits but without the colour edits (what the colour edits are
    #: judged against)
    baseline: list[Skin]
    after: list[Skin]


class SkinGuard:
    """The faces of one image and the skin colour they have before an edit."""

    def __init__(self, small: F32, found: list[tuple[faces.Face, Skin]]) -> None:
        self.small = small
        self._found = found

    @classmethod
    def for_image(cls, image: F32) -> "SkinGuard | None":
        """A guard for `image`, or None if there are no faces to protect (or no face model)."""
        if not faces.available():
            return None
        height, width = image.shape[:2]
        factor = max(1.0, max(height, width) / DETECT_SIDE)
        small = image
        if factor > 1.0:
            size = (round(width / factor), round(height / factor))
            small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        found: list[tuple[faces.Face, Skin]] = []
        for face in faces.detect(small)[:MAX_FACES]:
            if face.w < MIN_FACE_FRACTION * small.shape[1]:
                continue
            colour = measure(small, face)
            if colour is not None:
                found.append((face, colour))
        return cls(small, found) if found else None

    def touches(self, mask: F32, threshold: float) -> bool:
        """Does `mask` (at the size of `self.small`) exceed `threshold` anywhere in the measured
        centre of a face? An edit whose mask does not cannot change what the guard measures."""
        if mask.shape[:2] != self.small.shape[:2]:
            raise ValueError("the mask must have the size of the guard's image")
        for face, _ in self._found:
            window = _centre(face, mask.shape[0], mask.shape[1])
            if window is not None and float(mask[window].max()) > threshold:
                return True
        return False

    def choose(self, render: Callable[[float], F32]) -> GuardResult:
        """The strongest of `SCALES` for which every face keeps natural skin. `render(scale)`
        returns the edited `self.small` at that strength; at scale 0 it has the tone edits
        (exposure, contrast, ...) but no temperature, saturation or vibrance. Only the colour
        edits are judged: the result is compared with that baseline, not with the original.
        A face that can be measured in the baseline but not after the edit fails the scale."""
        baseline_image = render(0.0)
        rows: list[tuple[faces.Face, Skin, Skin]] = []
        for face, original in self._found:
            base = measure(baseline_image, face)
            if base is not None:
                rows.append((face, original, base))
        before = [original for _, original, _ in rows]
        baseline = [base for _, _, base in rows]
        if not rows:
            return GuardResult(1.0, 0, before, baseline, baseline)
        for scale in SCALES[:-1]:
            edited = render(scale)
            after = [measure(edited, face) for face, _, _ in rows]
            if all(a is not None and skin_ok(b, a) for b, a in zip(baseline, after, strict=True)):
                return GuardResult(scale, len(rows), before, baseline, [a for a in after if a])
        return GuardResult(SCALES[-1], len(rows), before, baseline, baseline)


def scaled_value(value: float, scale: float) -> float:
    """`value` times `scale` (no negative zero)."""
    return value * scale + 0.0


def scaled(params: AdjustParams, scale: float) -> AdjustParams:
    """`params` with temperature, saturation and vibrance multiplied by `scale`."""
    return replace(
        params,
        temperature=params.temperature * scale,
        saturation=params.saturation * scale,
        vibrance=params.vibrance * scale,
    )


def record(
    ctx: ToolContext,
    result: GuardResult,
    temperature: float,
    to: float | None = None,
    regions: Sequence[str] = (),
) -> None:
    """Put the outcome in the report (`skin_guard`) and, if the edit was reduced, a hint.
    `to` is the final value of `temperature` (default: scaled by the guard); `regions` names
    the region edits that were scaled (none for an edit of the whole photo)."""
    if to is None:
        to = temperature * result.scale
    ctx.add_applied(
        {
            "skin_guard": {
                "faces": result.faces,
                "before": [s.as_dict() for s in result.before],
                "baseline": [s.as_dict() for s in result.baseline],
                "after": [s.as_dict() for s in result.after],
                "scaled_temperature_from": temperature,
                "to": to,
            }
        }
    )
    if result.scale < 1.0:
        what = "the warming and colour boost"
        if regions:
            names = " and ".join(dict.fromkeys(regions))
            what += f" of the {names} edit" + ("s" if len(regions) > 1 else "")
        ctx.add_hint(f"skin guard: reduced {what} to {result.scale:.0%} to keep skin tones natural")


def guard_adjust(image: F32, params: AdjustParams, ctx: ToolContext) -> AdjustParams:
    """`params`, scaled back if they would turn the skin of the faces in `image` unnatural."""
    if not (params.temperature or params.saturation or params.vibrance):
        return params
    guard = SkinGuard.for_image(image)
    if guard is None:
        return params
    result = guard.choose(lambda scale: adjust_image(guard.small, scaled(params, scale)))
    record(ctx, result, params.temperature)
    return scaled(params, result.scale) if result.scale < 1.0 else params

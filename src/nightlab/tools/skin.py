"""Skin guard: keeps skin tones natural when an edit changes colour.

Faces are detected (YuNet) on a reduced copy of the image. For each face the colour of the
skin is measured in a central part of the face box: the median a and b of the OkLab values of
skin-like pixels, expressed as a hue angle and a chroma (OkLCh). The edit is rendered at that
size with decreasing strength (temperature, tint, saturation and vibrance are scaled) until
the skin is acceptable. No model question is involved.

The guard has two parts:

- **the check**: an edit that would push the skin towards orange is scaled back until the
  skin of every face is acceptable again;
- **the correction**: skin that is still outside the natural range after the edit - because
  it already was (a photo developed too warm), or because the check could not do anything
  about it - is pulled back into it: the hue is rotated and the chroma reduced, but only on
  the pixels that look like skin, and only as far as the settings allow.

What acceptable means (`skin_ok`), in OkLCh, conservative on purpose:

- natural range: hue 20-80 degrees and a chroma that depends on the hue. The closer the hue
  is to orange (57 degrees), the lower the chroma a skin tone may keep (0.115 there, 0.13
  far from it). Typical skin in sRGB photographs (pale, tanned, dark, rosy) lies at hue
  30-76 and chroma 0.05-0.115; "orange skin" is a chroma above that around hue 50-65.
- the edit may raise the skin's chroma by at most 0.015 (about 15 % of a typical value) and
  pull its hue towards orange (57 degrees) by at most 4 degrees. A white balance warming moves
  yellowish skin down in hue and pinkish skin up, both towards 57, and always adds chroma.
- skin that already lay outside the natural range (warm artificial light) may not get worse
  and any move away from orange is fine.

Every threshold is in `nightlab.skin_settings.SkinSettings` and can be changed in the `[skin]`
table of the pipeline file.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from nightlab import faces
from nightlab.skin_settings import SkinSettings
from nightlab.tools.adjust import AdjustParams, _from_oklab, _to_oklab, adjust_image, oklch_chroma
from nightlab.tools.base import ToolContext
from nightlab.tools.colour import srgb_decode, srgb_encode

F32 = NDArray[Any]

#: The settings used when the caller has none.
DEFAULT_SETTINGS = SkinSettings()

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
#: The mask of the correction is broader than the one of the measurement: skin that is
#: already too orange (hue 56) or too yellow (hue 97) has to be found as well.
CORRECT_LIGHTNESS = (0.12, 0.98)
CORRECT_MIN_CHROMA = 0.015
#: How far the hue of a pixel may be from the hue of the skin of the face to be corrected
#: with it (degrees). Hair and the background of another colour are left alone.
CORRECT_HUE_WINDOW = 22.0
#: The mask of the correction fades out over this share of the face size.
FEATHER = 0.08


@dataclass(frozen=True)
class Skin:
    """The colour of skin: OkLCh hue angle in degrees and chroma."""

    hue: float
    chroma: float

    def as_dict(self) -> dict[str, float]:
        return {"hue": round(self.hue, 1), "chroma": round(self.chroma, 4)}


def measure(image: F32, face: faces.Face) -> Skin | None:
    """The skin colour in the centre of `face` (BGR float image, sRGB-encoded), or None if
    the region is too small or does not look like skin."""
    height, width = image.shape[:2]
    left = max(0, round(face.x + CENTRE_X[0] * face.w))
    right = min(width, round(face.x + CENTRE_X[1] * face.w))
    top = max(0, round(face.y + CENTRE_Y[0] * face.h))
    bottom = min(height, round(face.y + CENTRE_Y[1] * face.h))
    if right <= left or bottom <= top:
        return None
    region = image[top:bottom, left:right].reshape(-1, 3)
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


def _hue_distance(first: float, second: float) -> float:
    """The distance of two hue angles (0-360 degrees) on the circle."""
    return abs((first - second + 180.0) % 360.0 - 180.0)


def _reduced(image: F32) -> tuple[F32, float]:
    """The image reduced to `DETECT_SIDE` (the copy the guard works at) and the factor it was
    reduced by."""
    height, width = image.shape[:2]
    factor = max(1.0, max(height, width) / DETECT_SIDE)
    if factor <= 1.0:
        return image, 1.0
    size = (round(width / factor), round(height / factor))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), factor


def is_monochrome(image: F32, settings: SkinSettings = DEFAULT_SETTINGS) -> bool:
    """Is the photo black and white?

    Its mean chroma is below the threshold: it has no colour of its own, so a warming or a
    tint would only put a cast on it. A photo that is not black and white (a sepia print, a
    scene lit by warm lamps) has colour and is left alone.
    """
    if settings.monochrome_chroma <= 0:
        return False
    small, _ = _reduced(image)
    return oklch_chroma(small) < settings.monochrome_chroma


def _closeness(hue: float, settings: SkinSettings) -> float:
    """Distance of `hue` from orange, in degrees."""
    return _hue_distance(hue, settings.orange_hue)


def is_natural(skin: Skin, settings: SkinSettings = DEFAULT_SETTINGS) -> bool:
    """Is the skin in the natural range?"""
    return (
        settings.hue_min <= skin.hue <= settings.hue_max
        and skin.chroma <= settings.ceiling(skin.hue) + settings.tolerance_chroma
    )


def skin_ok(before: Skin, after: Skin, settings: SkinSettings = DEFAULT_SETTINGS) -> bool:
    """Is `after` an acceptable result of an edit of skin that was `before`?"""
    chroma_gain = after.chroma - before.chroma
    shift = _closeness(before.hue, settings) - _closeness(after.hue, settings)
    if chroma_gain > settings.max_chroma_gain:
        return False
    # a move towards orange only hurts when it makes things worse: skin that is already at or
    # below orange, or a result outside the natural range. Correcting a yellow cast (75 -> 60
    # degrees) inside the natural range is fine.
    if shift > settings.max_orange_shift and (
        before.hue <= settings.orange_hue or not is_natural(after, settings)
    ):
        return False
    if is_natural(after, settings):
        return True
    # outside the natural range (it was already, or the edit took it there): only if it did
    # not get worse
    low = settings.hue_min - settings.tolerance_hue
    high = max(settings.hue_max, before.hue) + settings.tolerance_hue
    return (
        chroma_gain <= settings.tolerance_chroma
        and shift <= settings.tolerance_hue
        and low <= after.hue <= high
    )


def target_skin(skin: Skin, settings: SkinSettings = DEFAULT_SETTINGS) -> Skin:
    """The natural colour of a skin: itself when it is natural, otherwise the nearest
    natural colour (the hue into the natural range, the chroma down to the ceiling)."""
    hue = min(max(skin.hue, settings.hue_min), settings.hue_max)
    return Skin(hue, min(skin.chroma, settings.ceiling(hue)))


def plan_correction(
    after: Skin, target: Skin, settings: SkinSettings = DEFAULT_SETTINGS
) -> tuple[float, float, bool]:
    """The hue rotation (degrees) and the chroma factor that bring `after` to `target`.

    The third value says whether the correction was enough: the limits of the settings were
    not reached. The chroma is only ever taken away, never added, so a black and white photo
    cannot get colour.
    """
    delta = (target.hue - after.hue + 180.0) % 360.0 - 180.0
    hue_delta = max(-settings.max_correct_hue, min(settings.max_correct_hue, delta))
    floor = max(after.chroma - settings.max_correct_chroma, 0.0)
    wanted = min(max(target.chroma, floor), after.chroma)
    factor = wanted / after.chroma if after.chroma > 1e-6 else 1.0
    # the correction is enough when it brings the skin back to the target (which is natural by
    # construction) without exceeding the limits of the settings
    complete = (
        abs(hue_delta - delta) <= settings.tolerance_hue
        and abs(wanted - target.chroma) <= settings.tolerance_chroma
        and is_natural(Skin(after.hue + hue_delta, wanted), settings)
    )
    return hue_delta, factor, complete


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
    #: the natural colour the guard aims at, per face
    target: list[Skin] = field(default_factory=list)


#: Whether the missing face model was already reported (the warning is said once).
_missing_model_warned = False


def reset_warnings() -> None:
    """Forget that the missing face model was already reported (used by the tests)."""
    global _missing_model_warned
    _missing_model_warned = False


def guard_unavailable(ctx: ToolContext) -> None:
    """Say that the skin guard cannot run because the face model is missing.

    Without the model no face is found and the guard does nothing - the protection of the
    skin would be gone without a word. The remark goes into the report of the photo, so the
    owner sees that the skin was not protected.
    """
    global _missing_model_warned
    if faces.available():
        return  # the model is there: the photo simply has no face to protect
    if not _missing_model_warned:
        _missing_model_warned = True
        ctx.logger.warning(
            "the skin guard cannot run: the face model (%s) is missing; "
            "download it with 'nightlab models download'",
            faces.MODEL_NAME,
        )
    ctx.add_hint(
        "skin guard: it could not run, the face model is missing ('nightlab models download')"
    )
    ctx.add_applied({"skin_guard": {"faces": 0, "unavailable": "the face model is missing"}})


class SkinGuard:
    """The faces of one image and the skin colour they have before an edit."""

    def __init__(
        self, small: F32, found: list[tuple[faces.Face, Skin]], factor: float = 1.0
    ) -> None:
        self.small = small
        self._found = found
        #: how much smaller the analysed copy is than the original
        self.factor = factor
        #: the faces with a measurable skin (filled by `choose`)
        self._rows: list[tuple[faces.Face, Skin, Skin]] = []

    @classmethod
    def for_image(cls, image: F32) -> "SkinGuard | None":
        """A guard for `image`, or None if there are no faces to protect (or no face model)."""
        small, factor = _reduced(image)
        return cls.for_small(small, factor)

    @classmethod
    def for_small(cls, small: F32, factor: float = 1.0) -> "SkinGuard | None":
        """A guard for the reduced copy of an image, or None if there are no faces to protect
        (or no face model)."""
        if not faces.available():
            return None
        found: list[tuple[faces.Face, Skin]] = []
        for face in faces.detect(small)[:MAX_FACES]:
            if face.w < MIN_FACE_FRACTION * small.shape[1]:
                continue
            colour = measure(small, face)
            if colour is not None:
                found.append((face, colour))
        return cls(small, found, factor) if found else None

    def choose(
        self, render: Callable[[float], F32], settings: SkinSettings = DEFAULT_SETTINGS
    ) -> GuardResult:
        """The strongest of `SCALES` for which every face keeps natural skin. `render(scale)`
        returns the edited `self.small` at that strength; at scale 0 it has the tone edits
        (exposure, contrast, ...) but no temperature, tint, saturation or vibrance. Only the
        colour edits are judged: the result is compared with that baseline, not with the
        original. A face that can be measured in the baseline but not after the edit fails the
        scale. A result that is not acceptable but can be repaired by a correction of the skin
        is accepted: the correction is planned and applied to the full-size image."""
        baseline_image = render(0.0)
        rows: list[tuple[faces.Face, Skin, Skin]] = []
        for face, original in self._found:
            base = measure(baseline_image, face)
            if base is not None:
                rows.append((face, original, base))
        self._rows = rows
        before = [original for _, original, _ in rows]
        baseline = [base for _, _, base in rows]
        if not rows:
            return GuardResult(1.0, 0, before, baseline, baseline)
        targets = [target_skin(base, settings) for base in baseline]
        for scale in SCALES[:-1]:
            edited = render(scale)
            measured = [measure(edited, face) for face, _, _ in rows]
            if any(a is None for a in measured):
                continue  # a face that cannot be measured fails this scale
            after = [a for a in measured if a is not None]
            if all(skin_ok(b, a, settings) for b, a in zip(baseline, after, strict=True)):
                return GuardResult(scale, len(rows), before, baseline, after, targets)
            if settings.correct and all(
                plan_correction(a, t, settings)[2] for a, t in zip(after, targets, strict=True)
            ):
                # the skin can be pulled back into the natural range: the edit may stay
                return GuardResult(scale, len(rows), before, baseline, after, targets)
        return GuardResult(SCALES[-1], len(rows), before, baseline, baseline, targets)

    def correct(
        self, image: F32, settings: SkinSettings = DEFAULT_SETTINGS, extra: float = 1.0
    ) -> tuple[F32, list[dict[str, Any]]]:
        """The image with the skin of every face pulled into the natural range.

        The correction is planned on the full-size image (the faces of the reduced copy are
        scaled up) and applied to the pixels that look like skin: the hue is rotated and the
        chroma reduced, no more than the settings allow. A face whose skin cannot be
        measured is left alone. `extra` is how much bigger the image is than the analysed
        copy, when the copy was reduced before the guard saw it.
        """
        notes: list[dict[str, Any]] = []
        if not settings.correct:
            return image, notes
        for face, _, base in self._rows:
            full = face.scaled(self.factor * extra)
            after = measure(image, full)
            if after is None:
                continue
            target = _correction_target(after, base, settings)
            if not _needs_correction(after, base, settings):
                continue
            hue_delta, factor, complete = plan_correction(after, target, settings)
            if not _correct_face(image, full, hue_delta, factor, after.hue):
                notes.append({"issue": "no skin pixels to correct", "hue": after.hue})
                continue
            notes.append(
                {
                    "hue": round(after.hue, 1),
                    "chroma": round(after.chroma, 4),
                    "target_hue": round(target.hue, 1),
                    "target_chroma": round(target.chroma, 4),
                    "hue_shift": round(hue_delta, 1),
                    "chroma_factor": round(factor, 3),
                    "complete": complete,
                }
            )
        return image, notes


def _correction_target(after: Skin, base: Skin, settings: SkinSettings = DEFAULT_SETTINGS) -> Skin:
    """The skin colour the correction aims at.

    The natural colour of the skin: the baseline pulled into the natural range when it is
    not natural itself, and the skin as it is now when that is natural and the baseline is
    not (the edit has already improved it).
    """
    if is_natural(after, settings) and not is_natural(base, settings):
        return after
    return target_skin(base, settings)


def _needs_correction(after: Skin, base: Skin, settings: SkinSettings = DEFAULT_SETTINGS) -> bool:
    """Has the skin to be corrected?

    Yes when it is outside the natural range, or when the edit changed it too much (the
    change is judged against the baseline, like `skin_ok`).
    """
    if not is_natural(after, settings):
        return True
    return not skin_ok(base, after, settings)


def _correct_face(
    image: F32, face: faces.Face, hue_delta: float, factor: float, hue_centre: float
) -> bool:
    """Rotate the hue and reduce the chroma of the skin pixels of `face` (in place).

    Only the pixels that look like the skin of this face are touched: their hue has to be
    near the hue of the skin (`hue_centre`). Hair, the background and the lips of another
    colour keep their colour, even when they lie inside the face box.

    Returns False when the face has no skin to correct.
    """
    height, width = image.shape[:2]
    left = max(0, int(face.x))
    top = max(0, int(face.y))
    right = min(width, math.ceil(face.x + face.w))
    bottom = min(height, math.ceil(face.y + face.h))
    if right <= left or bottom <= top:
        return False
    region = image[top:bottom, left:right]
    lab = _to_oklab(srgb_decode(region[..., ::-1]))
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    distance = np.abs((hue - hue_centre + 180.0) % 360.0 - 180.0)
    mask = (
        (lab[..., 0] >= CORRECT_LIGHTNESS[0])
        & (lab[..., 0] <= CORRECT_LIGHTNESS[1])
        & (chroma >= CORRECT_MIN_CHROMA)
        & (distance <= CORRECT_HUE_WINDOW)
    )
    if int(mask.sum()) < MIN_PIXELS:
        return False
    sigma = max(1.0, FEATHER * min(face.w, face.h))
    weight = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
    angle = np.radians(hue + hue_delta)
    new_chroma = chroma * factor
    mixed = lab.copy()
    mixed[..., 1] = lab[..., 1] * (1.0 - weight) + new_chroma * np.cos(angle) * weight
    mixed[..., 2] = lab[..., 2] * (1.0 - weight) + new_chroma * np.sin(angle) * weight
    image[top:bottom, left:right] = srgb_encode(np.clip(_from_oklab(mixed), 0.0, 1.0))[..., ::-1]
    return True


def scaled_value(value: float, scale: float) -> float:
    """`value` times `scale` (no negative zero)."""
    return value * scale + 0.0


def scaled(params: AdjustParams, scale: float) -> AdjustParams:
    """`params` with temperature, tint, saturation and vibrance multiplied by `scale`."""
    return replace(
        params,
        temperature=params.temperature * scale,
        tint=params.tint * scale,
        saturation=params.saturation * scale,
        vibrance=params.vibrance * scale,
    )


def without_colour(params: AdjustParams) -> AdjustParams:
    """`params` without the colour controls (temperature, tint, saturation, vibrance)."""
    return replace(params, temperature=0.0, tint=0.0, saturation=0.0, vibrance=0.0)


def thresholds_fired(
    result: GuardResult,
    settings: SkinSettings = DEFAULT_SETTINGS,
    corrections: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Which thresholds of the guard were hit by this photo, in words.

    It goes into the report, so that the numbers can be looked at next to the photos when the
    thresholds are calibrated.
    """
    fired: list[str] = []
    if result.scale < 1.0:
        fired.append(f"the edit was scaled to {result.scale:.0%}")
    for number, skin in enumerate(result.after, start=1):
        if skin.hue < settings.hue_min or skin.hue > settings.hue_max:
            fired.append(
                f"face {number}: the hue {skin.hue:.0f} is outside "
                f"{settings.hue_min:.0f}-{settings.hue_max:.0f}"
            )
        ceiling = settings.ceiling(skin.hue)
        if skin.chroma > ceiling + settings.tolerance_chroma:
            fired.append(
                f"face {number}: the chroma {skin.chroma:.3f} is above the ceiling {ceiling:.3f}"
            )
    for note in corrections or []:
        fired.append(
            f"the skin was pulled back (hue {note.get('hue', 0):.0f} to "
            f"{note.get('target_hue', 0):.0f}, chroma {note.get('chroma', 0):.3f} to "
            f"{note.get('target_chroma', 0):.3f})"
        )
    return fired


def record(
    ctx: ToolContext,
    result: GuardResult,
    temperature: float,
    settings: SkinSettings = DEFAULT_SETTINGS,
    corrections: list[dict[str, Any]] | None = None,
) -> None:
    """Put the outcome in the report (`skin_guard`) and, if the edit was reduced or the skin
    was corrected, a hint."""
    to = temperature * result.scale
    ctx.add_applied(
        {
            "skin_guard": {
                "faces": result.faces,
                "before": [s.as_dict() for s in result.before],
                "baseline": [s.as_dict() for s in result.baseline],
                "after": [s.as_dict() for s in result.after],
                "target": [s.as_dict() for s in result.target],
                "scaled_temperature_from": temperature,
                "to": to,
                "scale": result.scale,
                "settings": settings.as_dict(),
                "corrections": list(corrections or []),
                "thresholds": thresholds_fired(result, settings, corrections),
            }
        }
    )
    if result.scale < 1.0:
        ctx.add_hint(
            f"skin guard: reduced the warming and colour boost to {result.scale:.0%} "
            "to keep skin tones natural"
        )
    if corrections:
        shifted = sum(1 for note in corrections if note.get("hue_shift"))
        ctx.add_hint(
            f"skin guard: pulled the skin of {len(corrections)} face(s) back into the "
            f"natural range ({shifted} with a hue shift)"
        )


def guard_edit(
    image: F32,
    params: AdjustParams,
    ctx: ToolContext,
    settings: SkinSettings | None = None,
) -> tuple[AdjustParams, F32]:
    """`params`, scaled back if they would turn the skin of the faces unnatural, and the
    edited image with the skin corrected.

    A photo without colour (a black and white one) keeps none: the colour edits are dropped.
    The thresholds are the ones of the context (`[skin]` in the pipeline file), unless
    `settings` says otherwise.
    """
    if settings is None:
        settings = ctx.skin
    small, factor = _reduced(image)
    if is_monochrome(small, settings):
        plain = without_colour(params)
        if plain != params:
            ctx.add_hint(
                "skin guard: the photo has no colour; the warming and colour boost were dropped"
            )
        record(ctx, GuardResult(1.0, 0, [], [], []), params.temperature, settings)
        return plain, adjust_image(image, plain)
    guard = SkinGuard.for_small(small, factor)
    if guard is None:
        guard_unavailable(ctx)
        return params, adjust_image(image, params)
    result = guard.choose(lambda scale: adjust_image(guard.small, scaled(params, scale)), settings)
    final = scaled(params, result.scale) if result.scale < 1.0 else params
    edited = adjust_image(image, final)
    edited, corrections = guard.correct(edited, settings)
    record(ctx, result, params.temperature, settings, corrections)
    return final, edited

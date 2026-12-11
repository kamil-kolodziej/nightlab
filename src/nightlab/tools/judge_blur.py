"""`blur` judge: rejects photos that are blurry everywhere."""

from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from nightlab import faces
from nightlab.preview import load_preview
from nightlab.tools.base import JudgeInput, ToolContext, Verdict, check_unknown_options

GRID = 8
THRESHOLDS = {"low": 50.0, "medium": 80.0, "high": 120.0}
#: Thresholds for the sharpness of the largest face (same strictness names).
FACE_THRESHOLDS = {"low": 25.0, "medium": 40.0, "high": 60.0}
FACE_CROP_SIDE = 256
#: Faces narrower than this (pixels of the preview) are too small to judge.
MIN_FACE_SIDE = 48
USE_FACES = ("auto", "yes", "no")
#: The contrast the sharpness is measured against, in grey levels. The score is scaled with
#: it, so that a sharp picture gives about the same numbers as the old measure did.
REFERENCE_CONTRAST = 50.0
#: A tile with less contrast than this (grey levels) says nothing about the sharpness.
MIN_CONTRAST = 2.0
#: A picture darker than this (mean luma) is too dark to judge the sharpness: it is
#: underexposed, not out of focus. The `exposure` judge gives the true reason (#4).
MIN_LUMA = 8.0


def mean_luma(preview: NDArray[Any]) -> float:
    """The mean brightness of the preview (0-255)."""
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY) if preview.ndim == 3 else preview
    return float(gray.mean())


def sharpness_score(preview: NDArray[Any]) -> float:
    """The sharpness of the sharpest part of the picture.

    The Laplacian variance of a tile says how much detail there is, not how sharp it is: a
    picture with a lot of contrast has a high variance even when every edge is blurred, and
    a picture with little detail (fog, a small subject on a plain background) has a low one
    even when it is in focus.

    The measure is the variance of the Laplacian of the sharpest tile divided by the square
    of the contrast of that tile: it says how much of the contrast of the tile is in the
    sharpest detail, and it does not depend on how much contrast the picture has. The score
    is scaled with the contrast of a typical picture, so that the numbers stay in the same
    range as before.

    A tile with no real edge says nothing about the sharpness and is skipped. The picture is
    filtered with a median filter first, so that the noise of the sensor does not count as
    detail.
    """
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY) if preview.ndim == 3 else preview
    if gray.dtype == np.uint8:
        gray = cv2.medianBlur(gray, 3)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    height, width = laplacian.shape
    rows = np.linspace(0, height, GRID + 1, dtype=int)
    cols = np.linspace(0, width, GRID + 1, dtype=int)
    best = 0.0
    for i in range(GRID):
        for j in range(GRID):
            if rows[i + 1] <= rows[i] or cols[j + 1] <= cols[j]:
                continue
            tile = laplacian[rows[i] : rows[i + 1], cols[j] : cols[j + 1]]
            contrast = float(gray[rows[i] : rows[i + 1], cols[j] : cols[j + 1]].std())
            if contrast < MIN_CONTRAST:
                continue
            best = max(best, float(tile.var()) / (contrast * contrast))
    return best * REFERENCE_CONTRAST * REFERENCE_CONTRAST


def face_sharpness_score(preview: NDArray[Any], face: faces.Face) -> float | None:
    """Laplacian variance inside the face box (reduced to 256 px), None if the face is tiny."""
    height, width = preview.shape[:2]
    left, top = max(0, int(face.x)), max(0, int(face.y))
    right, bottom = min(width, int(face.x + face.w)), min(height, int(face.y + face.h))
    if min(right - left, bottom - top) < MIN_FACE_SIDE:
        return None
    crop = preview[top:bottom, left:right]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    side = max(gray.shape)
    if side > FACE_CROP_SIDE:
        scale = FACE_CROP_SIDE / side
        size = (max(1, round(gray.shape[1] * scale)), max(1, round(gray.shape[0] * scale)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


_auto_hint_given = False


def _auto_hint() -> list[str]:
    """One hint per run that faces were skipped because the model is not downloaded."""
    global _auto_hint_given
    if _auto_hint_given:
        return []
    _auto_hint_given = True
    return ["faces not used: run `nightlab models download yunet` to judge sharpness by faces"]


class BlurJudge:
    """Reports `sharpness` and rejects photos below the strictness threshold.

    If a face is found (`use_faces`), the photo is also kept when the largest face is sharp
    enough (`face_sharpness`): a portrait with a soft background is not blurry.

    A photo that is too dark to judge (`min_luma`) is never rejected as blurry: it is
    underexposed, not out of focus, and the `exposure` judge says so.
    """

    name = "blur"
    steps = frozenset({"cull"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = False

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(
            options, {"strictness", "threshold", "use_faces", "face_threshold", "min_luma"}
        )
        strictness = options.get("strictness", "low")
        if strictness not in THRESHOLDS:
            errors.append(f"strictness must be one of {', '.join(THRESHOLDS)} (got {strictness!r})")
        for key in ("threshold", "face_threshold"):
            if key in options:
                value = options[key]
                if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
                    errors.append(f"{key} must be a positive number (got {value!r})")
        if "min_luma" in options:
            value = options["min_luma"]
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not 0 <= value < 255
            ):
                errors.append(f"min_luma must be a number from 0 to 255 (got {value!r})")
        if options.get("use_faces", "auto") not in USE_FACES:
            errors.append(f"use_faces must be one of {', '.join(USE_FACES)}")
        return errors

    def requirements_for(self, options: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
        return {"models": (faces.MODEL_NAME,)} if options.get("use_faces") == "yes" else {}

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        strictness = ctx.options.get("strictness", "low")
        threshold = float(ctx.options.get("threshold", THRESHOLDS[strictness]))
        face_threshold = float(ctx.options.get("face_threshold", FACE_THRESHOLDS[strictness]))
        min_luma = float(ctx.options.get("min_luma", MIN_LUMA))
        preview = load_preview(photo)
        sharpness = sharpness_score(preview)
        scores = {"sharpness": sharpness}
        use_faces = ctx.options.get("use_faces", "auto")
        hints: list[str] = []
        face_sharpness = None
        if use_faces == "auto" and not faces.available():
            hints = _auto_hint()
        elif use_faces != "no":
            found = faces.detect(preview)
            scores["faces"] = float(len(found))
            if found:
                face_sharpness = face_sharpness_score(preview, found[0])
        if face_sharpness is not None:
            scores["face_sharpness"] = face_sharpness
        if sharpness >= threshold or (face_sharpness or 0.0) >= face_threshold:
            return Verdict(keep=True, scores=scores, hints=hints)
        if mean_luma(preview) < min_luma:
            # too dark to judge: the noise is stronger than the detail (#4)
            return Verdict(
                keep=True,
                scores=scores,
                hints=[*hints, "too dark to judge the sharpness"],
            )
        reason = f"blurry (sharpness {sharpness:.0f} < {threshold:g}"
        if face_sharpness is not None:
            reason += f", face sharpness {face_sharpness:.0f} < {face_threshold:g}"
        return Verdict(keep=False, reason=reason + ")", scores=scores, hints=hints)

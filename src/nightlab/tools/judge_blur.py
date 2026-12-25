"""`blur` judge: rejects photos that are blurry everywhere."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from nightlab import faces
from nightlab.preview import load_preview
from nightlab.tools.base import JudgeInput, ToolContext, Verdict, check_unknown_options
from nightlab.tools.exposure_limits import MAX_MEAN_LUMA, MIN_MEAN_LUMA

GRID = 8
PERCENTILE = 90
THRESHOLDS = {"low": 50.0, "medium": 80.0, "high": 120.0}
#: Thresholds for the sharpness of the largest face (same strictness names).
FACE_THRESHOLDS = {"low": 25.0, "medium": 40.0, "high": 60.0}
FACE_CROP_SIDE = 256
#: Faces whose box is shorter than this (pixels of the preview) are too small to judge.
MIN_FACE = faces.FaceFilter(min_side=48)
USE_FACES = ("auto", "yes", "no")


def unmeasurable_exposure(preview: NDArray[Any]) -> str:
    """The reason, if the preview is too dark or too bright to measure its sharpness (mean
    luma beyond the `exposure` judge's default limits), else an empty string."""
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY) if preview.ndim == 3 else preview
    mean = float(gray.mean())
    if mean < MIN_MEAN_LUMA:
        return f"too dark to judge the sharpness (mean luma {mean:.0f})"
    if mean > MAX_MEAN_LUMA:
        return f"too bright to judge the sharpness (mean luma {mean:.0f})"
    return ""


def sharpness_score(preview: NDArray[Any]) -> float:
    """90th percentile of the Laplacian variance over an 8x8 grid of tiles.

    With a shallow depth of field only part of the frame is sharp; the percentile finds it
    while an out-of-focus or motion-blurred frame is soft in every tile.
    """
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY) if preview.ndim == 3 else preview
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    height, width = laplacian.shape
    rows = np.linspace(0, height, GRID + 1, dtype=int)
    cols = np.linspace(0, width, GRID + 1, dtype=int)
    variances = [
        float(laplacian[rows[i] : rows[i + 1], cols[j] : cols[j + 1]].var())
        for i in range(GRID)
        for j in range(GRID)
        if rows[i + 1] > rows[i] and cols[j + 1] > cols[j]
    ]
    return float(np.percentile(variances, PERCENTILE))


def face_sharpness_score(preview: NDArray[Any], face: faces.Face) -> float | None:
    """Laplacian variance inside the face box (reduced to 256 px), None if the face is tiny."""
    height, width = preview.shape[:2]
    left, top = max(0, int(face.x)), max(0, int(face.y))
    right, bottom = min(width, int(face.x + face.w)), min(height, int(face.y + face.h))
    visible = replace(face, x=left, y=top, w=right - left, h=bottom - top)  # the part in frame
    if not MIN_FACE.accepts(visible, preview.shape):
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

    A preview that is far too dark or too bright has no measurable sharpness (noise or clipped
    areas decide the score): a photo that fails the sharpness test is then rejected with that
    reason ("too dark to judge the sharpness"), not as blurry.
    """

    name = "blur"
    steps = frozenset({"cull"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = False

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(
            options, {"strictness", "threshold", "use_faces", "face_threshold"}
        )
        strictness = options.get("strictness", "low")
        if strictness not in THRESHOLDS:
            errors.append(f"strictness must be one of {', '.join(THRESHOLDS)} (got {strictness!r})")
        for key in ("threshold", "face_threshold"):
            if key in options:
                value = options[key]
                if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
                    errors.append(f"{key} must be a positive number (got {value!r})")
        if options.get("use_faces", "auto") not in USE_FACES:
            errors.append(f"use_faces must be one of {', '.join(USE_FACES)}")
        return errors

    def requirements_for(self, options: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
        return {"models": (faces.MODEL_NAME,)} if options.get("use_faces") == "yes" else {}

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        strictness = ctx.options.get("strictness", "low")
        threshold = float(ctx.options.get("threshold", THRESHOLDS[strictness]))
        face_threshold = float(ctx.options.get("face_threshold", FACE_THRESHOLDS[strictness]))
        preview = load_preview(photo)
        unmeasurable = unmeasurable_exposure(preview)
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
        if unmeasurable:
            return Verdict(keep=False, reason=unmeasurable, scores=scores, hints=hints)
        reason = f"blurry (sharpness {sharpness:.0f} < {threshold:g}"
        if face_sharpness is not None:
            reason += f", face sharpness {face_sharpness:.0f} < {face_threshold:g}"
        return Verdict(keep=False, reason=reason + ")", scores=scores, hints=hints)

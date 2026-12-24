"""`eyes` judge: rejects photos whose main face has both eyes closed."""

from typing import Any

from nightlab import face_mesh, faces
from nightlab.preview import load_preview
from nightlab.tools.base import JudgeInput, ToolContext, Verdict, check_unknown_options

DEFAULT_MAX_FACES = 5
#: Faces whose box is shorter than this (pixels of the preview) are too small to read the eyes.
MIN_FACE = faces.FaceFilter(min_side=40)
BLINK_THRESHOLDS = {"low": 0.6, "medium": 0.5, "high": 0.4}


class EyesJudge:
    """Reports `eyes_open` (1 minus the larger blink score of the largest face).

    The photo is rejected only if both eyes of the largest face are closed (blink at least
    `blink_threshold`); closed eyes of a smaller face only produce a hint. Photos without
    a usable face are kept and get no score.
    """

    name = "eyes"
    steps = frozenset({"cull"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = False
    requires_packages = ("onnxruntime",)
    requires_programs: tuple[str, ...] = ()
    requires_models = (faces.MODEL_NAME, face_mesh.LANDMARKS_MODEL, face_mesh.BLENDSHAPES_MODEL)

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(options, {"max_faces", "blink_threshold", "strictness"})
        if options.get("strictness", "low") not in BLINK_THRESHOLDS:
            errors.append(f"strictness must be one of {', '.join(BLINK_THRESHOLDS)}")
        if "max_faces" in options:
            value = options["max_faces"]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                errors.append(f"max_faces must be an integer >= 1 (got {value!r})")
        if "blink_threshold" in options:
            value = options["blink_threshold"]
            if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value <= 1:
                errors.append(f"blink_threshold must be a number above 0 and at most 1 ({value!r})")
        return errors

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        options = ctx.options
        threshold = float(
            options.get("blink_threshold", BLINK_THRESHOLDS[options.get("strictness", "low")])
        )
        preview = load_preview(photo)
        detected = faces.detect(preview)
        if not detected or not MIN_FACE.accepts(detected[0], preview.shape):
            return Verdict(keep=True)  # no face worth judging (the largest one decides)
        found = faces.usable(detected, preview.shape, MIN_FACE)
        found = found[: int(options.get("max_faces", DEFAULT_MAX_FACES))]

        main_blinks = face_mesh.blink_scores(preview, found[0])
        if main_blinks is None:
            hint = "eyes: no landmarks found for the largest face, not judged"
            return Verdict(keep=True, hints=[hint])
        scores = {"eyes_open": 1.0 - max(main_blinks)}
        hints = []
        for face in found[1:]:
            blinks = face_mesh.blink_scores(preview, face)
            if blinks is not None and min(blinks) >= threshold:
                hints.append("a smaller face has closed eyes")
                break
        if min(main_blinks) >= threshold:
            reason = f"eyes closed (blink {main_blinks[0]:.2f} / {main_blinks[1]:.2f})"
            return Verdict(keep=False, reason=reason, scores=scores, hints=hints)
        return Verdict(keep=True, scores=scores, hints=hints)

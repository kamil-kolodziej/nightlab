"""`eyes` judge: rejects photos whose main face has both eyes closed."""

from typing import Any

from nightlab import face_mesh, faces
from nightlab.preview import load_preview
from nightlab.tools.base import JudgeInput, ToolContext, Verdict, check_unknown_options

DEFAULT_MAX_FACES = 5
#: Faces narrower than this (pixels of the preview) are too small to read the eyes.
MIN_FACE_SIDE = 40
BLINK_THRESHOLDS = {"low": 0.6, "medium": 0.5, "high": 0.4}
#: The laugh score above which the closed eyes of the main face are a laughter (#15).
DEFAULT_LAUGH_THRESHOLD = 0.35


class EyesJudge:
    """Reports `eyes_open` (1 minus the larger blink score of the largest face).

    The photo is rejected only if both eyes of the largest face are closed (blink at least
    `blink_threshold`). Two cases keep such a photo anyway (the owner's decision, #15):
    the person is laughing and the photo shows a group (one person with closed eyes does
    not spoil a photo of many people). Closed eyes of a smaller face only produce a hint.
    Photos without a usable face are kept and get no score.
    """

    name = "eyes"
    steps = frozenset({"cull"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = False
    requires_packages = ("onnxruntime",)
    requires_programs: tuple[str, ...] = ()
    requires_models = (faces.MODEL_NAME, face_mesh.LANDMARKS_MODEL, face_mesh.BLENDSHAPES_MODEL)

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(
            options, {"max_faces", "blink_threshold", "strictness", "laugh_threshold"}
        )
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
        if "laugh_threshold" in options:
            value = options["laugh_threshold"]
            if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value <= 1:
                errors.append(f"laugh_threshold must be a number above 0 and at most 1 ({value!r})")
        return errors

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        options = ctx.options
        threshold = float(
            options.get("blink_threshold", BLINK_THRESHOLDS[options.get("strictness", "low")])
        )
        laugh_threshold = float(options.get("laugh_threshold", DEFAULT_LAUGH_THRESHOLD))
        preview = load_preview(photo)
        detected = faces.detect(preview)
        if not detected or min(detected[0].w, detected[0].h) < MIN_FACE_SIDE:
            return Verdict(keep=True)  # no face worth judging (the largest one decides)
        found = [f for f in detected if min(f.w, f.h) >= MIN_FACE_SIDE]
        found = found[: int(options.get("max_faces", DEFAULT_MAX_FACES))]

        main = face_mesh.face_expression(preview, found[0])
        if main is None:
            hint = "eyes: no landmarks found for the largest face, not judged"
            return Verdict(keep=True, hints=[hint])
        main_blinks = (main[0], main[1])
        scores = {"eyes_open": 1.0 - max(main_blinks)}
        hints = []
        closed = 0
        judged = 0
        for face in found:
            expression = main if face is found[0] else face_mesh.face_expression(preview, face)
            if expression is None:
                continue
            judged += 1
            if min(expression[0], expression[1]) >= threshold:
                closed += 1
                if face is not found[0]:
                    hints.append("a smaller face has closed eyes")
        if min(main_blinks) < threshold:
            return Verdict(keep=True, scores=scores, hints=hints)

        # Both eyes of the main face are closed: the photo is a bad one, unless the person
        # is laughing or the photo shows a group of people (#15).
        reason = f"eyes closed (blink {main_blinks[0]:.2f} / {main_blinks[1]:.2f})"
        if main[2] >= laugh_threshold:
            hints.append("the eyes are closed, but the person is laughing")
            return Verdict(keep=True, scores=scores, hints=hints)
        if len(found) > 1:
            if judged > 1 and closed == judged:
                reason = f"every face of the group has closed eyes (blink {main_blinks[0]:.2f})"
                return Verdict(keep=False, reason=reason, scores=scores, hints=hints)
            hints.append("one person has closed eyes in a photo of a group")
            return Verdict(keep=True, scores=scores, hints=hints)
        return Verdict(keep=False, reason=reason, scores=scores, hints=hints)

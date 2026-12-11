"""`vlm_judge`: asks the local vision-language model to judge a photo (cull step)."""

from typing import Any

from nightlab import vlm
from nightlab.tools.base import (
    JudgeInput,
    ToolContext,
    Verdict,
    check_number,
    check_unknown_options,
)
from nightlab.tools.vlm_base import VlmToolBase
from nightlab.vlm.images import photo_preview

PROMPT_NAME = "vlm_judge"
SCHEMA_VERSION = 2
DEFAULT_EYES_CONFIDENCE = 0.8

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "technical": {"type": "integer", "minimum": 1, "maximum": 10},
        "aesthetic": {"type": "integer", "minimum": 1, "maximum": 10},
        "subject": {"type": "string", "maxLength": 200},
        "main_face": {
            "type": "object",
            "properties": {
                "present": {"type": "boolean"},
                "eyes_closed": {"type": "boolean"},
                "laughing": {"type": "boolean"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["present", "eyes_closed", "laughing", "confidence"],
            "additionalProperties": False,
        },
        "people": {"type": "integer", "minimum": 0, "maximum": 100},
        "exposure_intent": {
            "type": "string",
            "enum": ["ok", "intentionally dark/bright", "underexposed", "overexposed"],
        },
        "issues": {
            "type": "array",
            "items": {"type": "string", "maxLength": 120},
            "maxItems": 5,
        },
        "keep_recommendation": {"type": "boolean"},
        "reason": {"type": "string", "maxLength": 240},
    },
    "required": [
        "technical",
        "aesthetic",
        "subject",
        "main_face",
        "people",
        "exposure_intent",
        "issues",
        "keep_recommendation",
        "reason",
    ],
    "additionalProperties": False,
}


class VlmJudge(VlmToolBase):
    """Scores `vlm_technical`, `vlm_aesthetic` and `vlm_eyes_closed` (0 to 1) for every photo.

    By default it rejects only photos whose main face has closed eyes with high confidence;
    closed eyes of a person who is laughing and closed eyes in a photo of a group are kept
    (the owner decides that such a photo is worth keeping, #15). Rejecting by technical
    score is available but off.
    """

    name = "vlm_judge"
    steps = frozenset({"cull"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = False

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(
            options, {"reject_eyes", "eyes_confidence", "reject_technical_below"}
        )
        if "reject_eyes" in options and not isinstance(options["reject_eyes"], bool):
            errors.append("reject_eyes must be true or false")
        errors += check_number(options, "eyes_confidence", 0, 1, low_open=True)
        errors += check_number(options, "reject_technical_below", 0, 10, integer=True)
        return errors

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        runtime = vlm.active_runtime()
        request = vlm.VlmRequest(
            photo=photo.stem,
            tool=self.name,
            step=ctx.step,
            prompt=vlm.load_prompt(PROMPT_NAME),
            user_text="Judge this photograph.",
            images=[photo_preview(photo, runtime.settings.preview_side)],
            schema=SCHEMA,
            schema_version=SCHEMA_VERSION,
            fallback="kept the photo",
        )
        answer = runtime.ask(request)
        if answer is None:
            ctx.add_applied({"answer": None, "rejected": None})
            return Verdict(keep=True)
        runtime.remember(photo.stem, "subject", str(answer["subject"]))
        face = answer["main_face"]
        eyes = float(face["confidence"]) if face["present"] and face["eyes_closed"] else 0.0
        scores = {
            "vlm_technical": float(answer["technical"]),
            "vlm_aesthetic": float(answer["aesthetic"]),
            "vlm_eyes_closed": eyes,
        }
        reason, hints = self._decision(answer, eyes, ctx.options)
        ctx.add_applied({"answer": answer, "rejected": reason})
        if reason:
            return Verdict(keep=False, reason=reason, scores=scores, hints=hints)
        return Verdict(keep=True, scores=scores, hints=hints)

    @staticmethod
    def _decision(
        answer: dict[str, Any], eyes: float, options: dict[str, Any]
    ) -> tuple[str | None, list[str]]:
        """(the reason to reject the photo, the hints); the reason is None when it is kept.

        Closed eyes are not a reason to reject a photo when the person is laughing or
        when the photo shows a group: one person with closed eyes does not spoil a photo
        of many people (#15).
        """
        why = str(answer["reason"]).strip()
        suffix = f" - {why}" if why else ""
        threshold = float(options.get("eyes_confidence", DEFAULT_EYES_CONFIDENCE))
        hints: list[str] = []
        if options.get("reject_eyes", True) and eyes and eyes >= threshold:
            face = answer["main_face"]
            if bool(face["laughing"]):
                hints.append("the eyes are closed, but the person is laughing")
                return None, hints
            if int(answer["people"]) > 1:
                hints.append("one person has closed eyes in a photo of a group")
                return None, hints
            return f"vlm: eyes closed (confidence {eyes:.2f}){suffix}", hints
        below = int(options.get("reject_technical_below", 0))
        if below and int(answer["technical"]) <= below:
            return f"vlm: technical quality {answer['technical']}/10{suffix}", hints
        return None, hints

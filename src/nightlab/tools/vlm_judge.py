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
#: from this many subjects, one of them with closed eyes does not reject the photo
GROUP_PEOPLE = 3

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "technical": {"type": "integer", "minimum": 1, "maximum": 10},
        "aesthetic": {"type": "integer", "minimum": 1, "maximum": 10},
        "main_face": {
            "type": "object",
            "properties": {
                "present": {"type": "boolean"},
                "eyes_closed": {"type": "boolean"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "laughing": {"type": "boolean"},
            },
            "required": ["present", "eyes_closed", "confidence", "laughing"],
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

    By default it rejects only photos whose main face has closed eyes with high confidence,
    unless that person is laughing or it is a group photo; rejecting by technical score is
    available but off.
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
        issues = [vlm.latin_text(str(item)) for item in answer["issues"]]
        answer = {
            **answer,
            "reason": vlm.latin_text(str(answer["reason"])),
            "issues": [item for item in issues if item],
        }
        face = answer["main_face"]
        eyes = float(face["confidence"]) if face["present"] and face["eyes_closed"] else 0.0
        scores = {
            "vlm_technical": float(answer["technical"]),
            "vlm_aesthetic": float(answer["aesthetic"]),
            "vlm_eyes_closed": eyes,
        }
        reason, hints = self._rejection(answer, eyes, ctx.options)
        ctx.add_applied({"answer": answer, "rejected": reason})
        if reason:
            return Verdict(keep=False, reason=reason, scores=scores)
        return Verdict(keep=True, scores=scores, hints=hints)

    @staticmethod
    def _rejection(
        answer: dict[str, Any], eyes: float, options: dict[str, Any]
    ) -> tuple[str | None, list[str]]:
        """The reason to reject the photo (prefixed `vlm:`) or None, and the hints of a kept one."""
        why = str(answer["reason"]).strip()
        suffix = f" - {why}" if why else ""
        threshold = float(options.get("eyes_confidence", DEFAULT_EYES_CONFIDENCE))
        hints: list[str] = []
        if options.get("reject_eyes", True) and eyes and eyes >= threshold:
            if answer["main_face"]["laughing"]:
                hints.append("closed eyes kept: the person is laughing")
            elif answer["people"] >= GROUP_PEOPLE:
                hints.append(f"closed eyes kept: group photo ({answer['people']} people)")
            else:
                return f"vlm: eyes closed (confidence {eyes:.2f}){suffix}", []
        below = int(options.get("reject_technical_below", 0))
        if below and int(answer["technical"]) < below:
            return f"vlm: technical quality {answer['technical']}/10{suffix}", []
        return None, hints

"""`exposure` judge: rejects only extreme cases of clipped highlights/shadows and brightness."""

from typing import Any

import cv2
import numpy as np

from nightlab.preview import load_preview
from nightlab.tools.base import JudgeInput, ToolContext, Verdict, check_unknown_options
from nightlab.tools.exposure_limits import MAX_MEAN_LUMA, MIN_MEAN_LUMA

HIGHLIGHT_LEVEL = 250
SHADOW_LEVEL = 5
#: Moderate clipping above these percentages gets a hint (the photo is still kept).
HINT_HIGHLIGHTS = 5.0
HINT_SHADOWS = 15.0

#: strictness -> (max % clipped highlights, max % clipped shadows, min mean luma, max mean luma)
LIMITS: dict[str, tuple[float, float, float, float]] = {
    "low": (40.0, 90.0, MIN_MEAN_LUMA, MAX_MEAN_LUMA),
    "medium": (25.0, 75.0, 15.0, 240.0),
    "high": (15.0, 60.0, 25.0, 230.0),
}
OVERRIDES = ("max_highlights", "max_shadows", "min_luma", "max_luma")


class ExposureJudge:
    """Reports `clipped_highlights`, `clipped_shadows` (percent) and `mean_luma` (0-255)."""

    name = "exposure"
    steps = frozenset({"cull"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = False

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(options, {"strictness", *OVERRIDES})
        strictness = options.get("strictness", "low")
        if strictness not in LIMITS:
            errors.append(f"strictness must be one of {', '.join(LIMITS)} (got {strictness!r})")
        for key in OVERRIDES:
            if key not in options:
                continue
            value = options[key]
            top = 100 if key in ("max_highlights", "max_shadows") else 255
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not 0 < value <= top
            ):
                errors.append(f"{key} must be a number above 0 and at most {top} (got {value!r})")
        return errors

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        defaults = LIMITS[ctx.options.get("strictness", "low")]
        limits = [
            float(ctx.options.get(key, default))
            for key, default in zip(OVERRIDES, defaults, strict=True)
        ]
        max_highlights, max_shadows, min_luma, max_luma = limits
        gray = cv2.cvtColor(load_preview(photo), cv2.COLOR_BGR2GRAY)
        highlights = float(np.mean(gray >= HIGHLIGHT_LEVEL) * 100)
        shadows = float(np.mean(gray <= SHADOW_LEVEL) * 100)
        mean = float(gray.mean())
        scores = {"clipped_highlights": highlights, "clipped_shadows": shadows, "mean_luma": mean}

        reason = ""
        if highlights > max_highlights:
            reason = f"too bright ({highlights:.0f} % highlights clipped)"
        elif mean > max_luma:
            reason = f"too bright (mean luma {mean:.0f} > {max_luma:g})"
        elif shadows > max_shadows:
            reason = f"too dark ({shadows:.0f} % shadows clipped)"
        elif mean < min_luma:
            reason = f"too dark (mean luma {mean:.0f} < {min_luma:g})"
        if reason:
            return Verdict(keep=False, reason=reason, scores=scores)
        hints = []
        if highlights > HINT_HIGHLIGHTS:
            hints.append(f"{highlights:.0f} % highlights clipped")
        if shadows > HINT_SHADOWS:
            hints.append(f"{shadows:.0f} % shadows clipped")
        return Verdict(keep=True, scores=scores, hints=hints)

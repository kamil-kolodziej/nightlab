"""`blur` judge: rejects photos that are blurry everywhere."""

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from nightlab.preview import load_preview
from nightlab.tools.base import JudgeInput, ToolContext, Verdict, check_unknown_options

GRID = 8
PERCENTILE = 90
THRESHOLDS = {"low": 50.0, "medium": 80.0, "high": 120.0}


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


class BlurJudge:
    """Reports `sharpness` and rejects photos below the strictness threshold."""

    name = "blur"
    steps = frozenset({"cull"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = False

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(options, {"strictness", "threshold"})
        strictness = options.get("strictness", "low")
        if strictness not in THRESHOLDS:
            errors.append(f"strictness must be one of {', '.join(THRESHOLDS)} (got {strictness!r})")
        if "threshold" in options:
            value = options["threshold"]
            if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
                errors.append(f"threshold must be a positive number (got {value!r})")
        return errors

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        threshold = float(
            ctx.options.get("threshold", THRESHOLDS[ctx.options.get("strictness", "low")])
        )
        sharpness = sharpness_score(load_preview(photo))
        if sharpness < threshold:
            return Verdict(
                keep=False,
                reason=f"blurry (sharpness {sharpness:.0f} < {threshold:g})",
                scores={"sharpness": sharpness},
            )
        return Verdict(keep=True, scores={"sharpness": sharpness})

"""`aesthetic` judge: NIMA (MobileNet) aesthetic score, for ranking."""

from typing import Any

import cv2
import numpy as np

from nightlab.onnx_runtime import get_session
from nightlab.preview import load_preview
from nightlab.tools.base import JudgeInput, ToolContext, Verdict, check_unknown_options

MODEL_NAME = "nima-mobilenet"
INPUT_SIDE = 224


class AestheticJudge:
    """Reports `aesthetic` (mean of the model's 1-10 score distribution).

    It never rejects unless `reject_below` is set.
    """

    name = "aesthetic"
    steps = frozenset({"cull"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = False
    requires_packages = ("onnxruntime",)
    requires_programs: tuple[str, ...] = ()
    requires_models = (MODEL_NAME,)

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(options, {"reject_below"})
        if "reject_below" in options:
            value = options["reject_below"]
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not 1 <= value <= 10
            ):
                errors.append(f"reject_below must be a number from 1 to 10 (got {value!r})")
        return errors

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        preview = load_preview(photo, max_side=512)
        small = cv2.resize(preview, (INPUT_SIDE, INPUT_SIDE), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(small[:, :, ::-1]).astype(np.float32) / np.float32(127.5) - 1.0
        session = get_session(MODEL_NAME)
        output = session.run(None, {session.get_inputs()[0].name: rgb[None].astype(np.float32)})
        probabilities = np.asarray(output[0], dtype=np.float64).reshape(-1)
        total = float(probabilities.sum())
        if total <= 0:
            raise ValueError("the aesthetic model returned an empty distribution")
        score = float((probabilities / total) @ np.arange(1, probabilities.size + 1))
        scores = {"aesthetic": score}
        floor = ctx.options.get("reject_below")
        if floor is not None and score < float(floor):
            reason = f"low aesthetic score ({score:.1f} < {float(floor):g})"
            return Verdict(keep=False, reason=reason, scores=scores)
        return Verdict(keep=True, scores=scores)

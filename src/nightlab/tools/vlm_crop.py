"""`vlm_crop`: the local vision-language model proposes a crop and judges the level correction.

The tilt of the horizon is measured like the `level` tool does. When a tilt is found the
model sees the already levelled picture and confirms or vetoes it; a veto (also the answer
"none", which means "no rotation") leaves the picture unrotated and the crop is asked for
again on the original. The crop is a fraction of every
side, limited per side (`max_crop`) and by default kept in the aspect ratio of the photo.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from nightlab import vlm
from nightlab.tools.base import ToolContext, check_unknown_options, is_nan
from nightlab.tools.crop_level import (
    DEFAULT_MAX_ANGLE,
    DEFAULT_MIN_CONFIDENCE,
    MIN_CORRECTION,
    estimate_tilt,
    rotate_and_crop,
)
from nightlab.tools.editio import save_array, save_unchanged
from nightlab.tools.imageio import Image3, read_icc_profile, read_image, to_float
from nightlab.tools.vlm_base import VlmToolBase
from nightlab.vlm.images import encode_jpeg

PROMPT_NAME = "vlm_crop"
SCHEMA_VERSION = 1
DEFAULT_MAX_CROP = 0.15
FALLBACK_LEVEL = "applied the level correction only, no crop"
FALLBACK_VETOED = "level was vetoed: left the photo unrotated and uncropped"
MIN_SIDE_PIXELS = 8
SIDES = ("left", "top", "right", "bottom")

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        **{side: {"type": "number", "minimum": 0, "maximum": 0.5} for side in SIDES},
        "level": {"type": "string", "enum": ["confirm", "veto", "none"]},
        "reason": {"type": "string", "maxLength": 240},
    },
    "required": [*SIDES, "level", "reason"],
    "additionalProperties": False,
}


def final_crop(
    sides: Sequence[float], free_aspect: bool, max_crop: float, width: int, height: int
) -> tuple[float, float, float, float, list[str]]:
    """The crop rectangle (left, top, right, bottom edges as fractions of the image) for the
    fractions removed from the (left, top, right, bottom) sides, plus what had to be clamped.

    Every side is limited to `max_crop`. Unless `free_aspect`, the rectangle keeps the aspect
    ratio of the image: it is as large as the smaller of the two proposed extents allows, is
    centred on the proposal and stays within the per-side limit.
    """
    clamped = []
    kept = []
    for name, value in zip(SIDES, sides, strict=True):
        limited = min(max(float(value), 0.0), max_crop)
        if limited != value:
            clamped.append(f"{name} {value:g} -> {limited:g}")
        kept.append(limited)
    left, top, right, bottom = kept
    if free_aspect:
        return left, top, 1.0 - right, 1.0 - bottom, clamped
    extent = min(1.0 - left - right, 1.0 - top - bottom)
    centre_x, centre_y = (left + 1.0 - right) / 2, (top + 1.0 - bottom) / 2
    low = max(0.0, 1.0 - extent - max_crop)
    high = min(max_crop, 1.0 - extent)
    new_left = min(max(centre_x - extent / 2, low), high)
    new_top = min(max(centre_y - extent / 2, low), high)
    return new_left, new_top, new_left + extent, new_top + extent, clamped


def _preview(image: Image3, side: int) -> bytes:
    height, width = image.shape[:2]
    shrink = min(1.0, side / max(height, width))
    small = to_float(image)
    if shrink < 1.0:
        size = (max(1, round(width * shrink)), max(1, round(height * shrink)))
        small = cv2.resize(small, size, interpolation=cv2.INTER_AREA)
    return encode_jpeg(np.rint(np.clip(small, 0.0, 1.0) * 255.0).astype(np.uint8))


def _between(value: Any, low: float, high: float, include_high: bool = True) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int | float)
        and not is_nan(value)
        and low < value
        and (value <= high if include_high else value < high)
    )


class VlmCrop(VlmToolBase):
    name = "vlm_crop"
    steps = frozenset({"crop"})
    accepts = frozenset({"tiff", "jpeg"})
    produces: str | None = None

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(
            options, {"free_aspect", "max_crop", "max_angle", "min_confidence"}
        )
        if "free_aspect" in options and not isinstance(options["free_aspect"], bool):
            errors.append("free_aspect must be true or false")
        if "max_crop" in options and not _between(options["max_crop"], 0, 0.5, False):
            errors.append("max_crop must be a number above 0 and below 0.5")
        if "max_angle" in options and not _between(options["max_angle"], 0, 15):
            errors.append("max_angle must be a number above 0 and at most 15 (degrees)")
        if "min_confidence" in options and not _between(options["min_confidence"], 0, 1):
            errors.append("min_confidence must be a number above 0 and at most 1")
        return errors

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        options = ctx.options
        image = read_image(input_path)
        icc = read_icc_profile(input_path)
        tilt = self._tilt(image, options)
        levelled = rotate_and_crop(image, tilt[0]) if tilt else None
        shown = levelled if levelled is not None else image
        info = {"detected_degrees": tilt[0] if tilt else None, "decision": "none", "rotated": False}

        answer = self._ask(shown, ctx, self._text(tilt, True))
        if answer is None:  # the light alternative: level alone
            info["decision"] = "fallback"
            info["rotated"] = levelled is not None
            ctx.add_applied({"level": info, "crop": None})
            if levelled is None:
                return save_unchanged(input_path, out_dir)
            return save_array(input_path, out_dir, levelled, icc)
        base = shown
        if tilt:
            info["decision"] = "confirm" if answer["level"] == "confirm" else "veto"
            if info["decision"] == "veto":
                base = image
                answer = self._ask(image, ctx, self._text(tilt, False), FALLBACK_VETOED)
            info["rotated"] = info["decision"] == "confirm"
        sides = [0.0] * 4 if answer is None else [float(answer[side]) for side in SIDES]
        height, width = base.shape[:2]
        left, top, right, bottom, clamped = final_crop(
            sides,
            bool(options.get("free_aspect", False)),
            float(options.get("max_crop", DEFAULT_MAX_CROP)),
            width,
            height,
        )
        if clamped:
            vlm.active_runtime().note_problem(
                ctx.photo_id, self.name, ctx.step, "clamped", "; ".join(clamped),
                "clamped to the limits",
            )  # fmt: skip
        x0, y0 = round(left * width), round(top * height)
        x1, y1 = round(right * width), round(bottom * height)
        cropped = (
            x1 - x0 >= MIN_SIDE_PIXELS
            and y1 - y0 >= MIN_SIDE_PIXELS
            and ((x0, y0, x1, y1) != (0, 0, width, height))
        )
        crop_info = {
            **dict(zip(SIDES, sides, strict=True)),
            "pixels": [x0, y0, x1, y1],
            "reason": "" if answer is None else vlm.latin_text(str(answer["reason"])),
        }
        ctx.add_applied({"level": info, "crop": crop_info if cropped else None})
        result = base[y0:y1, x0:x1] if cropped else base
        if not cropped and base is image:
            return save_unchanged(input_path, out_dir)
        return save_array(input_path, out_dir, result, icc)

    @staticmethod
    def _tilt(image: Image3, options: dict[str, Any]) -> tuple[float, float] | None:
        found = estimate_tilt(image, float(options.get("max_angle", DEFAULT_MAX_ANGLE)))
        minimum = float(options.get("min_confidence", DEFAULT_MIN_CONFIDENCE))
        if found is None or found[1] < minimum or abs(found[0]) < MIN_CORRECTION:
            return None
        return found

    @staticmethod
    def _text(tilt: tuple[float, float] | None, corrected: bool) -> str:
        if tilt is None:
            return "No tilt was detected. Propose a crop, or none."
        if not corrected:
            return "No tilt correction is applied to this picture. Propose a crop, or none."
        return (
            f"A horizon tilt of {tilt[0]:+.1f} degrees was detected (confidence {tilt[1]:.2f}) "
            "and the picture you see has already been rotated to correct it. Confirm or veto "
            "the correction and propose a crop, or none."
        )

    def _ask(
        self, image: Image3, ctx: ToolContext, text: str, fallback: str = FALLBACK_LEVEL
    ) -> dict[str, Any] | None:
        runtime = vlm.active_runtime()
        return runtime.ask(
            vlm.VlmRequest(
                photo=ctx.photo_id,
                tool=self.name,
                step=ctx.step,
                prompt=vlm.load_prompt(PROMPT_NAME),
                user_text=text,
                images=[_preview(image, runtime.settings.preview_side)],
                schema=SCHEMA,
                schema_version=SCHEMA_VERSION,
                fallback=fallback,
            )
        )

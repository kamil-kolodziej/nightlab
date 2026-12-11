"""`vlm_edit`: the local vision-language model suggests global corrections in a loop.

Each round the model sees the photo with the corrections so far applied and suggests an
additional change (the parameters of the `adjust` tool). The suggestions accumulate, are
clamped to limits and are applied once to the original at the end, so the file is encoded
only once. The loop stops when the model says it is done or after `iterations` rounds.
"""

from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from nightlab import vlm
from nightlab.tools.adjust import PARAMETERS, AdjustParams, adjust_image, measure_cast
from nightlab.tools.base import ToolContext, check_number, check_unknown_options
from nightlab.tools.editio import load_edit, save_edit, save_unchanged
from nightlab.tools.exif import Metadata, read_metadata
from nightlab.tools.skin import guard_edit
from nightlab.tools.vlm_base import VlmToolBase
from nightlab.vlm.images import encode_jpeg

PROMPT_NAME = "vlm_edit"
SCHEMA_VERSION = 3
DEFAULT_ITERATIONS = 2
MAX_ITERATIONS = 5
DEFAULT_MAX_EXPOSURE = 1.0
DEFAULT_MAX_OTHER = 0.6
#: Colour temperature and tint are limited separately: warming everything turns skin orange.
DEFAULT_MAX_TEMPERATURE = 0.15
DEFAULT_MAX_TINT = 0.15

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        **{
            name: {"type": "number", "minimum": low, "maximum": high}
            for name, (low, high) in PARAMETERS.items()
        },
        "done": {"type": "boolean"},
        # the controls whose correction from an earlier round is too strong and is undone
        "undo": {
            "type": "array",
            "items": {"type": "string", "enum": list(PARAMETERS)},
            "maxItems": len(PARAMETERS),
        },
        "rationale": {"type": "string", "maxLength": 240},
    },
    "required": [*PARAMETERS, "done", "rationale"],
    "additionalProperties": False,
}


def exif_summary(meta: Metadata) -> str:
    """ISO, shutter time, aperture and focal length, as far as they are known."""
    parts = []
    if meta.iso is not None:
        parts.append(f"ISO {meta.iso}")
    if isinstance(meta.exposure_time, Fraction):
        time = meta.exposure_time
        parts.append(f"1/{round(1 / time)} s" if 0 < time < 1 else f"{float(time):g} s")
    if isinstance(meta.f_number, Fraction):
        parts.append(f"f/{float(meta.f_number):g}")
    if isinstance(meta.focal_length, Fraction):
        parts.append(f"{float(meta.focal_length):g} mm")
    return ", ".join(parts) if parts else "unknown"


def _preview_jpeg(image: Any) -> bytes:
    return encode_jpeg(np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8))


class VlmEdit(VlmToolBase):
    name = "vlm_edit"
    steps = frozenset({"develop"})
    accepts = frozenset({"tiff", "jpeg"})
    produces: str | None = None

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return [
            *check_unknown_options(
                options,
                {
                    "iterations",
                    "max_exposure",
                    "max_other",
                    "max_temperature",
                    "max_tint",
                    "skin_guard",
                    "white_balance_guard",
                },
            ),
            *check_number(options, "iterations", 1, MAX_ITERATIONS, integer=True),
            *check_number(options, "max_exposure", 0, 2.0, low_open=True),
            *check_number(options, "max_other", 0, 1.0, low_open=True),
            *check_number(options, "max_temperature", 0, 1.0),
            *check_number(options, "max_tint", 0, 1.0),
            *(
                ["skin_guard must be true or false"]
                if not isinstance(options.get("skin_guard", True), bool)
                else []
            ),
            *(
                ["white_balance_guard must be true or false"]
                if not isinstance(options.get("white_balance_guard", True), bool)
                else []
            ),
        ]

    def requirements_for(self, options: dict[str, Any]) -> dict[str, tuple[str, ...]]:
        return {"models": ("yunet",)} if options.get("skin_guard", True) is True else {}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        runtime = vlm.active_runtime()
        iterations = int(ctx.options.get("iterations", DEFAULT_ITERATIONS))
        limits = {name: self._limit(name, ctx) for name in PARAMETERS}
        edit = load_edit(input_path)
        height, width = edit.image.shape[:2]
        side = runtime.settings.preview_side
        shrink = min(1.0, side / max(height, width))
        preview = edit.image
        if shrink < 1.0:
            size = (max(1, round(width * shrink)), max(1, round(height * shrink)))
            preview = cv2.resize(edit.image, size, interpolation=cv2.INTER_AREA)
        info = exif_summary(read_metadata(ctx.source_files))
        subject = runtime.recall(ctx.photo_id, "subject")
        # the white balance of the photo, measured outside the model: the model may neutralise
        # this cast, but it may not create one (see the clamp below)
        cast = measure_cast(edit.image)
        if ctx.options.get("white_balance_guard", True) is True:
            bounds = {
                "temperature": self._balance_bounds(cast[0], limits["temperature"]),
                "tint": self._balance_bounds(cast[1], limits["tint"]),
            }
        else:
            bounds = {}
        total = dict.fromkeys(PARAMETERS, 0.0)
        log: list[dict[str, Any]] = []
        for iteration in range(1, iterations + 1):
            shown = adjust_image(preview, AdjustParams(**total))
            answer = runtime.ask(
                vlm.VlmRequest(
                    photo=ctx.photo_id,
                    tool=self.name,
                    step=ctx.step,
                    prompt=vlm.load_prompt(PROMPT_NAME),
                    user_text=self._question(info, subject, total, iteration, iterations, cast),
                    images=[_preview_jpeg(shown)],
                    schema=SCHEMA,
                    schema_version=SCHEMA_VERSION,
                    fallback="stopped editing here and kept the corrections so far",
                )
            )
            if answer is None:
                break
            proposed = {n: float(answer[n]) for n in PARAMETERS if float(answer[n]) != 0}
            clamped = []
            for name in PARAMETERS:
                wanted = total[name] + float(answer[name])
                low, high = bounds.get(name, (-limits[name], limits[name]))
                kept = max(low, min(high, wanted)) + 0.0  # no negative zero
                if kept != wanted:
                    clamped.append(f"{name} {wanted:g} -> {kept:g}")
                total[name] = kept
            # a correction of an earlier round that is too strong is undone
            for name in answer.get("undo", []):
                if name in total and total[name] != 0:
                    clamped.append(f"{name} {total[name]:g} -> 0 (undo)")
                    total[name] = 0.0
            if clamped:
                runtime.note_problem(
                    ctx.photo_id,
                    self.name,
                    ctx.step,
                    "clamped",
                    "; ".join(clamped),
                    "clamped to the limits",
                )
            log.append(
                {
                    "iteration": iteration,
                    "proposed": proposed,
                    "undone": [name for name in answer.get("undo", []) if name in total],
                    "rationale": str(answer["rationale"]),
                    "done": bool(answer["done"]),
                }
            )
            if answer["done"]:
                break
        final = AdjustParams(**total)
        guarded = ctx.options.get("skin_guard", True) is True
        if guarded:
            final, result = guard_edit(edit.image, final, ctx, ctx.skin)
        else:
            result = adjust_image(edit.image, final)
        ctx.add_applied(
            {
                "iterations": log,
                "total": final.applied(),
                "white_balance": {"measured_cast": {"temperature": cast[0], "tint": cast[1]}},
            }
        )
        if final.is_zero() and not ctx.applied.get("skin_guard", {}).get("corrections"):
            return save_unchanged(input_path, out_dir)
        return save_edit(input_path, out_dir, result, edit)

    @staticmethod
    def _balance_bounds(cast: float, limit: float) -> tuple[float, float]:
        """How far the white balance may be moved: towards neutral, and no further.

        A photo that is warm (a negative cast) may be cooled, but not past the point where it
        is neutral; a photo that is cool may be warmed, but not past it; a photo whose white
        balance is already neutral keeps it. The limits of the configuration still apply.
        """
        low = max(-limit, min(0.0, cast))
        high = min(limit, max(0.0, cast))
        return low, high

    @staticmethod
    def _limit(name: str, ctx: ToolContext) -> float:
        """The largest total of control `name` over all rounds."""
        options = ctx.options
        if name == "exposure_ev":
            return float(options.get("max_exposure", DEFAULT_MAX_EXPOSURE))
        if name == "temperature":
            return float(options.get("max_temperature", DEFAULT_MAX_TEMPERATURE))
        if name == "tint":
            return float(options.get("max_tint", DEFAULT_MAX_TINT))
        return float(options.get("max_other", DEFAULT_MAX_OTHER))

    @staticmethod
    def _question(
        info: str,
        subject: str | None,
        total: dict[str, float],
        iteration: int,
        iterations: int,
        cast: tuple[float, float],
    ) -> str:
        so_far = ", ".join(f"{k} {v:g}" for k, v in total.items() if v != 0) or "none yet"
        lines = [f"Photo information: {info}."]
        if subject:
            lines.append(f"Scene: {subject}.")
        lines.append(
            f"Measured white balance: temperature {cast[0]:+.2f}, tint {cast[1]:+.2f} "
            "(0 leaves the photo as it is; a negative temperature cools it)."
        )
        lines.append(f"Corrections applied so far: {so_far}.")
        if so_far != "none yet":
            lines.append(
                "If one of the corrections so far is too strong, undo it: give 0 for it and "
                "name it in the undo list."
            )
        lines.append(f"Round {iteration} of at most {iterations}. Suggest the next change.")
        return "\n".join(lines)

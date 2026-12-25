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
from nightlab.tools.adjust import PARAMETERS, AdjustParams, adjust_image
from nightlab.tools.base import ToolContext, check_number, check_unknown_options
from nightlab.tools.editio import load_edit, save_edit, save_unchanged
from nightlab.tools.exif import Metadata, read_metadata
from nightlab.tools.skin import guard_adjust
from nightlab.tools.vlm_base import VlmToolBase
from nightlab.vlm.images import encode_jpeg

PROMPT_NAME = "vlm_edit"
SCHEMA_VERSION = 3
DEFAULT_ITERATIONS = 2
MAX_ITERATIONS = 5
DEFAULT_MAX_EXPOSURE = 1.0
DEFAULT_MAX_OTHER = 0.6
#: White balance belongs to the camera and the develop step: the model does not touch it.
WHITE_BALANCE = ("temperature", "tint")
EDIT_PARAMETERS = {k: v for k, v in PARAMETERS.items() if k not in WHITE_BALANCE}
#: Options of earlier versions: accepted and ignored, with one warning per run.
IGNORED_OPTIONS = ("max_temperature", "max_tint")

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        **{
            name: {"type": "number", "minimum": low, "maximum": high}
            for name, (low, high) in EDIT_PARAMETERS.items()
        },
        "done": {"type": "boolean"},
        "rationale": {"type": "string", "maxLength": 240},
    },
    "required": [*EDIT_PARAMETERS, "done", "rationale"],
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

    def __init__(self) -> None:
        self._warned_in: object = None  # the model session that has seen the warning

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return [
            *check_unknown_options(
                options,
                {"iterations", "max_exposure", "max_other", "skin_guard", *IGNORED_OPTIONS},
            ),
            *check_number(options, "iterations", 1, MAX_ITERATIONS, integer=True),
            *check_number(options, "max_exposure", 0, 2.0, low_open=True),
            *check_number(options, "max_other", 0, 1.0, low_open=True),
            *(
                ["skin_guard must be true or false"]
                if not isinstance(options.get("skin_guard", True), bool)
                else []
            ),
        ]

    def requirements_for(self, options: dict[str, Any]) -> dict[str, tuple[str, ...]]:
        return {"models": ("yunet",)} if options.get("skin_guard", True) is True else {}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        runtime = vlm.active_runtime()
        if self._warned_in is not runtime:
            self._warned_in = runtime
            for option in IGNORED_OPTIONS:
                if option in ctx.options:
                    ctx.logger.warning(
                        "vlm_edit: option '%s' has no effect any more "
                        "(the model no longer edits white balance); remove it",
                        option,
                    )
        iterations = int(ctx.options.get("iterations", DEFAULT_ITERATIONS))
        limits = {name: self._limit(name, ctx) for name in EDIT_PARAMETERS}
        edit = load_edit(input_path)
        height, width = edit.image.shape[:2]
        side = runtime.settings.preview_side
        shrink = min(1.0, side / max(height, width))
        preview = edit.image
        if shrink < 1.0:
            size = (max(1, round(width * shrink)), max(1, round(height * shrink)))
            preview = cv2.resize(edit.image, size, interpolation=cv2.INTER_AREA)
        info = exif_summary(read_metadata(ctx.source_files))
        total = dict.fromkeys(EDIT_PARAMETERS, 0.0)
        log: list[dict[str, Any]] = []
        for iteration in range(1, iterations + 1):
            shown = adjust_image(preview, AdjustParams(**total))
            answer = runtime.ask(
                vlm.VlmRequest(
                    photo=ctx.photo_id,
                    tool=self.name,
                    step=ctx.step,
                    prompt=vlm.load_prompt(PROMPT_NAME),
                    user_text=self._question(info, total, iteration, iterations),
                    images=[_preview_jpeg(shown)],
                    schema=SCHEMA,
                    schema_version=SCHEMA_VERSION,
                    fallback="stopped editing here and kept the corrections so far",
                )
            )
            if answer is None:
                break
            proposed = {n: float(answer[n]) for n in EDIT_PARAMETERS if float(answer[n]) != 0}
            clamped = []
            for name in EDIT_PARAMETERS:
                wanted = total[name] + float(answer[name])
                kept = max(-limits[name], min(limits[name], wanted)) + 0.0  # no negative zero
                if kept != wanted:
                    clamped.append(f"{name} {wanted:g} -> {kept:g}")
                total[name] = kept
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
                    "rationale": vlm.latin_text(str(answer["rationale"])),
                    "done": bool(answer["done"]),
                }
            )
            if answer["done"]:
                break
        final = AdjustParams(**total)
        if ctx.options.get("skin_guard", True) is True:
            final = guard_adjust(edit.image, final, ctx)
        ctx.add_applied({"iterations": log, "total": final.applied()})
        if final.is_zero():
            return save_unchanged(input_path, out_dir)
        return save_edit(input_path, out_dir, adjust_image(edit.image, final), edit)

    @staticmethod
    def _limit(name: str, ctx: ToolContext) -> float:
        """The largest total of control `name` over all rounds."""
        options = ctx.options
        if name == "exposure_ev":
            return float(options.get("max_exposure", DEFAULT_MAX_EXPOSURE))
        return float(options.get("max_other", DEFAULT_MAX_OTHER))

    @staticmethod
    def _question(info: str, total: dict[str, float], iteration: int, iterations: int) -> str:
        so_far = ", ".join(f"{k} {v:g}" for k, v in total.items() if v != 0) or "none yet"
        lines = [f"Photo information: {info}."]
        lines.append(f"Corrections applied so far: {so_far}.")
        lines.append(f"Round {iteration} of at most {iterations}. Suggest the next change.")
        return "\n".join(lines)

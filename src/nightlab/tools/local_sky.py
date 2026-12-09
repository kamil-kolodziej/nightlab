"""`sky` tool: darkens and adds contrast to the sky only (SegFormer segmentation, CPU)."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from nightlab.onnx_runtime import get_session
from nightlab.tools.base import ToolContext, check_unknown_options, is_nan
from nightlab.tools.colour import srgb_decode, srgb_encode
from nightlab.tools.develop_basic import saturate
from nightlab.tools.editio import load_edit, save_edit, save_unchanged
from nightlab.tools.guided import guided_filter
from nightlab.tools.imageio import F32
from nightlab.tools.local_clahe import apply_clahe
from nightlab.tools.sam import sam_from_models

MODEL_NAME = "segformer-b0-ade"
#: Index of "sky" among the 150 ADE20K classes of the model.
SKY_CLASS = 2
INPUT_SIDE = 512
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_DARKEN = 0.3
DEFAULT_CONTRAST = 0.3
DEFAULT_SATURATION = 0.1
DEFAULT_MIN_FRACTION = 0.05
#: Mask values below this are treated as "no sky" when cropping the work area.
ROI_MIN = 0.003
#: The mask is built at this long side and only upsampled inside the sky window.
WORK_SIDE = 1024
#: The refined mask is steepened between these two values.
STEEP_LOW, STEEP_HIGH = 0.35, 0.65
#: Least overlap (IoU) between the SAM mask and the segmentation to trust the SAM mask.
SAM_AGREEMENT = 0.5

Mask = NDArray[Any]


def sky_probability(image: F32) -> Mask:
    """Probability of sky per pixel of the 128x128 model output grid (BGR float input)."""
    rgb = np.ascontiguousarray(image[:, :, ::-1])
    small = cv2.resize(rgb, (INPUT_SIDE, INPUT_SIDE), interpolation=cv2.INTER_AREA)
    pixels = ((small - _MEAN) / _STD).transpose(2, 0, 1)[None].astype(np.float32)
    session = get_session(MODEL_NAME)
    logits = np.asarray(session.run(None, {session.get_inputs()[0].name: pixels})[0])[0]
    shifted = logits - logits.max(axis=0, keepdims=True)
    exp = np.exp(shifted)
    probability: Mask = (exp[SKY_CLASS] / exp.sum(axis=0)).astype(np.float32)
    return probability


def refined_mask(image: F32, probability: Mask) -> Mask:
    """Upsample the sky probability and snap it to the edges of the image (guided filter)."""
    height, width = image.shape[:2]
    upsampled = cv2.resize(probability, (width, height), interpolation=cv2.INTER_LINEAR)
    guide = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    radius = max(4, round(max(height, width) / 50))
    refined = guided_filter(guide, upsampled, radius, 1e-3)
    t = np.clip((refined - STEEP_LOW) / (STEEP_HIGH - STEEP_LOW), 0.0, 1.0)
    steep: Mask = (t * t * (3 - 2 * t)).astype(np.float32)
    return steep


class SkyTool:
    name = "sky"
    steps = frozenset({"local"})
    accepts = frozenset({"tiff", "jpeg"})
    produces: str | None = None
    requires_packages = ("onnxruntime",)
    requires_programs: tuple[str, ...] = ()
    requires_models = (MODEL_NAME,)

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(
            options, {"darken", "contrast", "saturation", "min_fraction", "mask"}
        )
        if "mask" in options and options["mask"] not in ("segformer", "sam"):
            errors.append('mask must be "segformer" or "sam"')
        for key, high in (("darken", 2.0), ("contrast", 1.0), ("saturation", 1.0)):
            if key in options and not _number_between(options[key], 0.0, high):
                errors.append(f"{key} must be a number from 0 to {high:g}")
        if "min_fraction" in options and not _number_between(options["min_fraction"], 0.0, 1.0):
            errors.append("min_fraction must be a number from 0 to 1")
        return errors

    def requirements_for(self, options: dict[str, Any]) -> dict[str, tuple[str, ...]]:
        """With `mask = "sam"` the SAM 2.1 model refines the segmentation."""
        return {"models": ("sam21-small",)} if options.get("mask") == "sam" else {}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        options = ctx.options
        edit = load_edit(input_path)
        probability = sky_probability(edit.image)
        fraction = float((probability > 0.5).mean())
        if fraction < float(options.get("min_fraction", DEFAULT_MIN_FRACTION)) or fraction == 0:
            ctx.add_hint("no sky detected")
            return save_unchanged(input_path, out_dir)

        image = edit.image
        height, width = image.shape[:2]
        factor = max(1.0, max(height, width) / WORK_SIDE)
        work = image
        if factor > 1.0:
            size = (round(width / factor), round(height / factor))
            work = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        mask_small = refined_mask(work, probability)
        if options.get("mask") == "sam":
            mask_small = self._sam_mask(work, probability, mask_small, ctx)
        rows = np.flatnonzero(mask_small.max(axis=1) > ROI_MIN)
        cols = np.flatnonzero(mask_small.max(axis=0) > ROI_MIN)
        if rows.size == 0 or cols.size == 0:
            ctx.add_hint("no sky detected")
            return save_unchanged(input_path, out_dir)

        small_h, small_w = mask_small.shape
        r0, r1 = max(0, rows[0] - 1), min(small_h, rows[-1] + 2)
        c0, c1 = max(0, cols[0] - 1), min(small_w, cols[-1] + 2)
        top, bottom = round(r0 * height / small_h), round(r1 * height / small_h)
        left, right = round(c0 * width / small_w), round(c1 * width / small_w)
        window = (slice(top, bottom), slice(left, right))
        blend = cv2.resize(
            mask_small[r0:r1, c0:c1], (right - left, bottom - top), interpolation=cv2.INTER_LINEAR
        )[:, :, None]

        original = image[window]
        graded = self._grade(original, options)
        image[window] = original * (1 - blend) + graded * blend  # in place: no second full copy
        return save_edit(input_path, out_dir, image, edit)

    @staticmethod
    def _sam_mask(work: F32, probability: Mask, segformer_mask: Mask, ctx: ToolContext) -> Mask:
        """The sky mask by SAM 2.1, prompted with the box of the segmented sky. If it does not
        agree with the segmentation (overlap below 50 %), the segmentation is used and the
        user is told."""
        rows, cols = np.nonzero(probability > 0.5)
        grid_h, grid_w = probability.shape
        work_h, work_w = work.shape[:2]
        box = (
            cols.min() / grid_w * work_w,
            rows.min() / grid_h * work_h,
            (cols.max() + 1) / grid_w * work_w,
            (rows.max() + 1) / grid_h * work_h,
        )
        sam = sam_from_models()
        sam.encode(np.rint(np.clip(work, 0.0, 1.0)[..., ::-1] * 255.0).astype(np.uint8))
        mask = refined_mask(work, sam.box_mask(box))
        a, b = mask > 0.5, segformer_mask > 0.5
        union = float((a | b).sum())
        if union == 0 or float((a & b).sum()) / union < SAM_AGREEMENT:
            ctx.add_hint("sky: the SAM mask does not match the segmentation; used the segmentation")
            return segformer_mask
        return mask

    @staticmethod
    def _grade(image: F32, options: dict[str, Any]) -> F32:
        """The sky look: darker (linear light), more local contrast, a little more colour."""
        darken = float(options.get("darken", DEFAULT_DARKEN))
        contrast = float(options.get("contrast", DEFAULT_CONTRAST))
        saturation = float(options.get("saturation", DEFAULT_SATURATION))
        darker = srgb_encode(srgb_decode(image) * np.float32(2.0**-darken))
        contrasted = apply_clahe(np.ascontiguousarray(darker), contrast)
        return saturate(contrasted, 1.0 + saturation)


def _number_between(value: Any, low: float, high: float) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int | float)
        and not is_nan(value)
        and low <= value <= high
    )

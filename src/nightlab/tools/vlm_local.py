"""`vlm_local`: region edits proposed by the local vision-language model.

The model names up to `max_regions` regions (sky, main subject, faces, background), each with
a box and small adjustments (exposure, contrast, saturation, temperature). The adjustments are
applied by the deterministic `adjust` maths inside a mask: SAM 2.1 prompted with the box, or a
soft box when SAM is not wanted or its mask is unusable (that fallback is reported).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from nightlab import vlm
from nightlab.tools.adjust import AdjustParams, adjust_image
from nightlab.tools.base import ToolContext, check_number, check_unknown_options
from nightlab.tools.editio import load_edit, save_edit, save_unchanged
from nightlab.tools.local_sky import ROI_MIN, WORK_SIDE, refined_mask
from nightlab.tools.sam import SamSegmenter, sam_from_models
from nightlab.tools.skin import GuardResult, SkinGuard, guard_unavailable, record, scaled_value
from nightlab.tools.vlm_base import VlmToolBase
from nightlab.vlm.images import file_preview

PROMPT_NAME = "vlm_local"
SCHEMA_VERSION = 2
REGIONS = ("sky", "main_subject", "faces", "background")
#: Regions that show people: their colour temperature is never edited.
PEOPLE_REGIONS = ("main_subject", "faces")
#: The model's native grid for boxes (Qwen3-VL grounding): 0 to 1000 in both directions.
GRID = 1000.0
#: Smallest box side, as a fraction of the image.
MIN_BOX_SIDE = 0.01
ACTIONS = ("exposure_ev", "contrast", "saturation", "temperature")
DEFAULT_MAX_REGIONS = 3
MAX_REGIONS_LIMIT = 6
DEFAULT_MAX_EXPOSURE = 0.7
DEFAULT_MAX_OTHER = 0.4
#: Share of the box's smaller side used for the soft edge of a box mask.
FEATHER = 0.15
#: A SAM mask covering less than this share of the image, or more than `MAX_COVER` while the
#: box covers little, is considered unusable.
MIN_COVER = 0.002
MAX_COVER = 0.97
#: The sky mask must cover at least this share of the picture.
SKY_MIN_COVER = 0.02
#: The sky mask must cover at least this share of the top strip of the picture: the sky is at
#: the top, a window or a picture on the wall is not.
SKY_TOP_COVER = 0.2
#: Words in the scene description of the judge that mean the photo was taken indoors.
INDOOR_WORDS = (
    "indoor",
    "inside",
    "interior",
    "room",
    "kitchen",
    "bedroom",
    "office",
    "hall",
    "hallway",
    "restaurant",
    "cafe",
    "café",
    "shop",
    "store",
    "church",
    "classroom",
    "staircase",
)

Mask = NDArray[Any]


@dataclass
class _Mask:
    """The mask of a region: the pixels, how it was made and how much of the picture it covers."""

    pixels: Mask
    method: str
    coverage: float
    #: The share of the picture the SAM mask covered, when it was rejected (None otherwise).
    sam_coverage: float | None = None


def _schema(max_regions: int) -> dict[str, Any]:
    number = {"type": "number", "minimum": -1, "maximum": 1}
    edit: dict[str, Any] = {
        "type": "object",
        "properties": {
            "region": {"type": "string", "enum": list(REGIONS)},
            "box": {
                "type": "array",
                "items": {"type": "number", "minimum": 0, "maximum": GRID},
                "minItems": 4,
                "maxItems": 4,
            },
            "exposure_ev": {"type": "number", "minimum": -2, "maximum": 2},
            "contrast": number,
            "saturation": number,
            "temperature": number,
            "reason": {"type": "string", "maxLength": 200},
        },
        "required": ["region", "box", *ACTIONS, "reason"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"edits": {"type": "array", "items": edit, "maxItems": max_regions}},
        "required": ["edits"],
        "additionalProperties": False,
    }


def box_fractions(box: list[float]) -> tuple[tuple[float, float, float, float], bool]:
    """A proposed box as fractions of the image, and whether it was given as fractions.

    The model answers on its 0-1000 grid. A box whose values are all at most 1 is taken as
    fractions already (a model that follows an older instruction), since a box on the grid
    that small would be a single point.
    """
    already = max(box) <= 1.0
    scale = 1.0 if already else GRID
    x0, y0, x1, y1 = (float(v) / scale for v in box)
    return (x0, y0, x1, y1), already


def _check_boxes(answer: dict[str, Any]) -> list[str]:
    problems = []
    for index, item in enumerate(answer["edits"], start=1):
        (x0, y0, x1, y1), _ = box_fractions(item["box"])
        if x1 - x0 < MIN_BOX_SIDE or y1 - y0 < MIN_BOX_SIDE:
            problems.append(f"edit {index}: the box needs x1 > x0 and y1 > y0")
    return problems


def _smooth(t: Mask) -> Mask:
    clipped = np.clip(t, 0.0, 1.0)
    return np.asarray(clipped * clipped * (3.0 - 2.0 * clipped), dtype=np.float32)


def mask_coverage(mask: Mask) -> float:
    """The share of the picture the mask covers (the pixels above half)."""
    return float((mask > 0.5).mean())


def box_mask(shape: tuple[int, int], box: tuple[float, float, float, float], ellipse: bool) -> Mask:
    """A soft mask of a box (x0, y0, x1, y1 in pixels): a rectangle that fades out at its edges
    (not at the image border) or an ellipse inscribed in it."""
    height, width = shape
    x0, y0, x1, y1 = box
    xs = np.arange(width, dtype=np.float32) + 0.5
    ys = np.arange(height, dtype=np.float32) + 0.5
    if ellipse:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        rx, ry = max((x1 - x0) / 2, 1e-3), max((y1 - y0) / 2, 1e-3)
        rho = np.sqrt(((ys[:, None] - cy) / ry) ** 2 + ((xs[None, :] - cx) / rx) ** 2)
        return 1.0 - _smooth((rho - 0.7) / 0.3)
    feather = max(FEATHER * min(x1 - x0, y1 - y0), 1e-3)
    inside_x = (xs >= x0) & (xs <= x1)
    inside_y = (ys >= y0) & (ys <= y1)
    # distance to each edge; an edge on the image border does not fade
    left = np.where(x0 <= 0.01 * width, np.inf, xs - x0)
    right = np.where(x1 >= 0.99 * width, np.inf, x1 - xs)
    top = np.where(y0 <= 0.01 * height, np.inf, ys - y0)
    bottom = np.where(y1 >= 0.99 * height, np.inf, y1 - ys)
    fade_x = _smooth(np.minimum(left, right) / feather) * inside_x
    fade_y = _smooth(np.minimum(top, bottom) / feather) * inside_y
    return np.asarray(fade_y[:, None] * fade_x[None, :], dtype=np.float32)


class VlmLocal(VlmToolBase):
    name = "vlm_local"
    steps = frozenset({"local"})
    accepts = frozenset({"tiff", "jpeg"})
    produces: str | None = None

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(
            options, {"max_regions", "mask", "max_exposure", "max_other", "skin_guard"}
        )
        if not isinstance(options.get("skin_guard", True), bool):
            errors.append("skin_guard must be true or false")
        errors += check_number(options, "max_regions", 1, MAX_REGIONS_LIMIT, integer=True)
        if "mask" in options and options["mask"] not in ("sam", "box"):
            errors.append('mask must be "sam" or "box"')
        errors += check_number(options, "max_exposure", 0, 2.0, low_open=True)
        errors += check_number(options, "max_other", 0, 1.0, low_open=True)
        return errors

    def requirements_for(self, options: dict[str, Any]) -> dict[str, tuple[str, ...]]:
        needs: dict[str, tuple[str, ...]] = {}
        if options.get("mask", "sam") != "box":
            needs = {"packages": ("onnxruntime",), "models": ("sam21-small",)}
        if options.get("skin_guard", True) is True:
            needs["models"] = (*needs.get("models", ()), "yunet")
        return needs

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        runtime = vlm.active_runtime()
        max_regions = int(ctx.options.get("max_regions", DEFAULT_MAX_REGIONS))
        answer = runtime.ask(
            vlm.VlmRequest(
                photo=ctx.photo_id,
                tool=self.name,
                step=ctx.step,
                prompt=vlm.load_prompt(PROMPT_NAME),
                user_text=f"Propose at most {max_regions} region edits (or none).",
                images=[file_preview(input_path, runtime.settings.preview_side, ctx.photo_id)],
                schema=_schema(max_regions),
                schema_version=SCHEMA_VERSION,
                fallback="left the photo unchanged",
                check=_check_boxes,
            )
        )
        if answer is None:
            ctx.add_applied({"regions": []})
            return save_unchanged(input_path, out_dir)
        edits = self._limited(self._with_fractions(answer["edits"], ctx), ctx)
        if not edits:
            ctx.add_applied({"regions": []})
            return save_unchanged(input_path, out_dir)
        edit = load_edit(input_path)
        applied = self._apply(edit.image, edits, ctx)
        ctx.add_applied({"regions": applied})
        if not applied:
            return save_unchanged(input_path, out_dir)
        return save_edit(input_path, out_dir, edit.image, edit)

    @staticmethod
    def _with_fractions(edits: list[dict[str, Any]], ctx: ToolContext) -> list[dict[str, Any]]:
        """The edits with every box as fractions of the image (a hint if it came as fractions)."""
        converted = []
        for item in edits:
            box, already = box_fractions(item["box"])
            if already:
                ctx.add_hint(
                    f"vlm_local: the box of the {item['region']} edit came as 0-1 fractions "
                    "instead of the 0-1000 grid; accepted"
                )
            converted.append({**item, "box": list(box)})
        return converted

    @staticmethod
    def _limited(edits: list[dict[str, Any]], ctx: ToolContext) -> list[dict[str, Any]]:
        """The edits with every action clamped to the configured limits; edits that change
        nothing are dropped. Each clamping is reported."""
        limits = {
            "exposure_ev": float(ctx.options.get("max_exposure", DEFAULT_MAX_EXPOSURE)),
            "contrast": float(ctx.options.get("max_other", DEFAULT_MAX_OTHER)),
            "saturation": float(ctx.options.get("max_other", DEFAULT_MAX_OTHER)),
            "temperature": float(ctx.options.get("max_other", DEFAULT_MAX_OTHER)),
        }
        kept = []
        for item in edits:
            changed = []
            limited = dict(item)
            for action in ACTIONS:
                value = float(item[action])
                limit = limits[action]
                if action == "temperature" and item["region"] in PEOPLE_REGIONS:
                    limit = 0.0  # warming or cooling people is how skin turns orange
                clamped = max(-limit, min(limit, value)) + 0.0  # no negative zero
                if clamped != value:
                    changed.append(f"{action} {value:g} -> {clamped:g}")
                limited[action] = clamped
            if changed:
                vlm.active_runtime().note_problem(
                    ctx.photo_id,
                    VlmLocal.name,
                    ctx.step,
                    "clamped",
                    f"{item['region']}: " + "; ".join(changed),
                    "clamped to the limits",
                )
            if any(limited[action] != 0 for action in ACTIONS):
                kept.append(limited)
        return kept

    def _apply(
        self, image: NDArray[Any], edits: list[dict[str, Any]], ctx: ToolContext
    ) -> list[dict[str, Any]]:
        height, width = image.shape[:2]
        factor = max(1.0, max(height, width) / WORK_SIDE)
        work = image
        if factor > 1.0:
            work = cv2.resize(
                image, (round(width / factor), round(height / factor)), interpolation=cv2.INTER_AREA
            )
        sam = self._segmenter(work, ctx) if ctx.options.get("mask", "sam") == "sam" else None
        masks = self._masks(work, edits, sam, ctx)
        edits, masks = self._sky_checked(edits, masks, ctx)
        if not edits:
            return []
        warmest = max((float(item["temperature"]) for item in edits), key=abs, default=0.0)
        guarded = ctx.options.get("skin_guard", True) is True
        guard = None
        result = None
        if guarded:
            edits, guard, result = self._guarded(work, edits, masks, ctx)
        applied = []
        for item, region in zip(edits, masks, strict=True):
            self._blend(image, region.pixels, item)
            entry = {
                "region": item["region"],
                "box": [float(v) for v in item["box"]],
                "mask": region.method,
                # how much of the picture the mask really covers (#9)
                "coverage": round(region.coverage, 4),
                **{action: float(item[action]) for action in ACTIONS},
                "reason": item["reason"],
            }
            if region.sam_coverage is not None:
                # the SAM mask was rejected: its own coverage says why (#9)
                entry["sam_coverage"] = round(region.sam_coverage, 4)
            applied.append(entry)
        if guard is not None and result is not None:
            image, corrections = guard.correct(image, ctx.skin, factor)
            record(ctx, result, warmest, ctx.skin, corrections)
        return applied

    def _sky_checked(
        self,
        edits: list[dict[str, Any]],
        masks: list[_Mask],
        ctx: ToolContext,
    ) -> tuple[list[dict[str, Any]], list[_Mask]]:
        """The edits without the sky edits that make no sense.

        The model sometimes calls the window of a room the sky, and darkening a window ruins
        the picture. A sky edit is only kept when the photo was not taken indoors and the mask
        really is the sky: it covers enough of the picture and reaches the top of it.
        """
        indoors = self._indoors(ctx)
        kept: list[dict[str, Any]] = []
        kept_masks: list[_Mask] = []
        for item, region in zip(edits, masks, strict=True):
            if item["region"] != "sky":
                kept.append(item)
                kept_masks.append(region)
                continue
            why = self._sky_problem(region.pixels, indoors)
            if why is None:
                kept.append(item)
                kept_masks.append(region)
                continue
            ctx.add_hint(f"vlm_local: the sky edit was dropped ({why})")
            vlm.active_runtime().note_problem(
                ctx.photo_id,
                self.name,
                ctx.step,
                "no_sky",
                f"sky: {why}",
                "left the sky alone",
                fallback=True,
            )
        return kept, kept_masks

    @staticmethod
    def _indoors(ctx: ToolContext) -> bool:
        """Does the scene description of the judge say that the photo was taken indoors?"""
        scene = (vlm.active_runtime().recall(ctx.photo_id, "subject") or "").lower()
        return any(word in scene for word in INDOOR_WORDS)

    @staticmethod
    def _sky_problem(mask: Mask, indoors: bool) -> str | None:
        """Why the sky edit makes no sense, or None when it is fine."""
        if indoors:
            return "the photo was taken indoors"
        cover = mask_coverage(mask)
        if cover < SKY_MIN_COVER:
            return f"the sky mask covers only {cover:.1%} of the picture"
        strip = mask[: max(1, mask.shape[0] // 10)]
        if float((strip > 0.5).mean()) < SKY_TOP_COVER:
            return "the sky mask does not reach the top of the picture"
        return None

    def _guarded(
        self,
        work: NDArray[Any],
        edits: list[dict[str, Any]],
        masks: list[_Mask],
        ctx: ToolContext,
    ) -> tuple[list[dict[str, Any]], SkinGuard | None, GuardResult | None]:
        """The edits, with temperature and saturation scaled back if they would turn the skin of
        the faces in the picture unnatural."""
        if not any(item["temperature"] or item["saturation"] for item in edits):
            return edits, None, None
        guard = SkinGuard.for_image(work)
        if guard is None:
            guard_unavailable(ctx)
            return edits, None, None

        def render(scale: float) -> NDArray[Any]:
            shown = guard.small.copy()
            for item, region in zip(edits, masks, strict=True):
                self._blend(shown, region.pixels, self._scaled_item(item, scale))
            return shown

        result = guard.choose(render, ctx.skin)
        return [self._scaled_item(item, result.scale) for item in edits], guard, result

    @staticmethod
    def _scaled_item(item: dict[str, Any], scale: float) -> dict[str, Any]:
        return {
            **item,
            "temperature": scaled_value(float(item["temperature"]), scale),
            "saturation": scaled_value(float(item["saturation"]), scale),
        }

    @staticmethod
    def _segmenter(work: NDArray[Any], ctx: ToolContext) -> SamSegmenter:
        sam = sam_from_models()
        rgb = np.rint(np.clip(work, 0.0, 1.0)[..., ::-1] * 255.0).astype(np.uint8)
        sam.encode(rgb)
        return sam

    def _masks(
        self,
        work: NDArray[Any],
        edits: list[dict[str, Any]],
        sam: SamSegmenter | None,
        ctx: ToolContext,
    ) -> list[_Mask]:
        """A mask (at working size) and a description of how it was made, per edit."""
        height, width = work.shape[:2]
        results: list[_Mask | None] = [None] * len(edits)
        for index, item in enumerate(edits):
            if item["region"] != "background":
                results[index] = self._region_mask(work, item, sam, ctx)
        subjects = [
            result.pixels
            for item, result in zip(edits, results, strict=True)
            if result is not None and item["region"] in ("main_subject", "faces")
        ]
        for index, item in enumerate(edits):
            if item["region"] != "background":
                continue
            x0, y0, x1, y1 = (float(v) for v in item["box"])
            box = (x0 * width, y0 * height, x1 * width, y1 * height)
            area = box_mask((height, width), box, False)
            if subjects:
                union = np.maximum.reduce(subjects)
                pixels = area * (1.0 - union)
                method = "inverse of the subject masks"
            else:
                pixels = area
                method = "box"
            results[index] = _Mask(pixels, method, mask_coverage(pixels))
        return [r for r in results if r is not None]

    def _region_mask(
        self, work: NDArray[Any], item: dict[str, Any], sam: SamSegmenter | None, ctx: ToolContext
    ) -> _Mask:
        height, width = work.shape[:2]
        x0, y0, x1, y1 = (float(v) for v in item["box"])
        box = (x0 * width, y0 * height, x1 * width, y1 * height)
        ellipse = item["region"] in ("main_subject", "faces")
        soft = box_mask((height, width), box, ellipse)
        if sam is None:
            return _Mask(soft, "box", mask_coverage(soft))
        try:
            probability = sam.box_mask(box)
        except ValueError as exc:
            return self._unusable_mask(soft, item, ctx, str(exc))
        mask = refined_mask(work, probability)
        cover = mask_coverage(mask)
        box_cover = (x1 - x0) * (y1 - y0)
        if cover < MIN_COVER or (cover > MAX_COVER and box_cover < 0.8):
            return self._unusable_mask(
                soft, item, ctx, f"the SAM mask covers {cover:.1%} of the image", cover
            )
        return _Mask(mask, "sam", cover)

    def _unusable_mask(
        self,
        soft: Mask,
        item: dict[str, Any],
        ctx: ToolContext,
        why: str,
        sam_coverage: float = 0.0,
    ) -> _Mask:
        vlm.active_runtime().note_problem(
            ctx.photo_id,
            self.name,
            ctx.step,
            "bad_mask",
            f"{item['region']}: {why}",
            "used a soft box mask instead",
            fallback=True,
        )
        return _Mask(
            soft, "box (sam mask unusable)", mask_coverage(soft), sam_coverage=sam_coverage
        )

    @staticmethod
    def _blend(image: NDArray[Any], mask_small: Mask, item: dict[str, Any]) -> None:
        """Apply the item's adjustments to `image` (in place) inside the mask."""
        height, width = image.shape[:2]
        rows = np.flatnonzero(mask_small.max(axis=1) > ROI_MIN)
        cols = np.flatnonzero(mask_small.max(axis=0) > ROI_MIN)
        if rows.size == 0 or cols.size == 0:
            return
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
        graded = adjust_image(original, AdjustParams(**{a: float(item[a]) for a in ACTIONS}))
        image[window] = original * (1 - blend) + graded * blend

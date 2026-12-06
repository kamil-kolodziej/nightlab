"""`face_light` tool: gently lifts dark faces with a soft elliptical mask, in linear light."""

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from nightlab import faces
from nightlab.tools.base import ToolContext, check_unknown_options
from nightlab.tools.colour import luminance, srgb_decode, srgb_encode
from nightlab.tools.editio import load_edit, save_edit, save_unchanged

DEFAULT_AMOUNT = 0.3
DEFAULT_MIN_GAP = 0.5
MAX_FACES = 5
#: Faces narrower than this fraction of the image width are ignored.
MIN_FACE_FRACTION = 0.03
DETECT_SIDE = 1024
#: Ellipse half axes relative to the face box; the mask is 1 inside CORE and 0 beyond EDGE.
HALF_AXIS = 0.6
CORE = 0.5
EDGE = 1.2

Mask = NDArray[Any]


def face_window(shape: tuple[int, int], face: faces.Face) -> tuple[slice, slice, Mask] | None:
    """Rows, columns and the feathered elliptical mask (1 inside, smoothly falling to 0) of the
    window around `face`; None if the window is outside the image."""
    height, width = shape
    cx, cy = face.x + face.w / 2, face.y + face.h / 2
    rx, ry = HALF_AXIS * face.w, HALF_AXIS * face.h
    left, right = max(0, int(cx - EDGE * rx)), min(width, int(cx + EDGE * rx) + 2)
    top, bottom = max(0, int(cy - EDGE * ry)), min(height, int(cy + EDGE * ry) + 2)
    if right <= left or bottom <= top:
        return None
    ys = (np.arange(top, bottom, dtype=np.float32) - np.float32(cy)) / np.float32(ry)
    xs = (np.arange(left, right, dtype=np.float32) - np.float32(cx)) / np.float32(rx)
    rho = np.sqrt(ys[:, None] ** 2 + xs[None, :] ** 2)
    t = np.clip((rho - CORE) / (EDGE - CORE), 0.0, 1.0)
    mask: Mask = (1.0 - (3 * t**2 - 2 * t**3)).astype(np.float32)
    return slice(top, bottom), slice(left, right), mask


def face_mask(shape: tuple[int, int], face: faces.Face) -> Mask:
    """The mask of `face` as a full-frame array (for tests and tools that need one)."""
    full = np.zeros(shape, dtype=np.float32)
    window = face_window(shape, face)
    if window is not None:
        rows, cols, mask = window
        full[rows, cols] = mask
    return full


class FaceLight:
    name = "face_light"
    steps = frozenset({"local"})
    accepts = frozenset({"tiff", "jpeg"})
    produces: str | None = None
    requires_packages: tuple[str, ...] = ()
    requires_programs: tuple[str, ...] = ()
    requires_models = (faces.MODEL_NAME,)

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(options, {"amount", "min_gap"})
        for key, low, high in (("amount", 0.0, 2.0), ("min_gap", 0.0, 5.0)):
            if key not in options:
                continue
            value = options[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or math.isnan(value)
                or not low <= value <= high
                or (key == "amount" and value == 0)
            ):
                shown = "above 0" if key == "amount" else str(low)
                errors.append(f"{key} must be a number from {shown} to {high:g} (EV)")
        return errors

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        amount = float(ctx.options.get("amount", DEFAULT_AMOUNT))
        min_gap = float(ctx.options.get("min_gap", DEFAULT_MIN_GAP))
        edit = load_edit(input_path)
        height, width = edit.image.shape[:2]
        found = [f for f in faces.detect(edit.image) if f.w >= MIN_FACE_FRACTION * width]
        found = found[:MAX_FACES]
        if not found:
            return save_unchanged(input_path, out_dir)

        small = cv2.resize(edit.image, (min(width, 512), min(height, 512)))
        median = float(np.median(luminance(srgb_decode(small))))
        lifts: list[tuple[slice, slice, Mask, float]] = []
        for face in found:
            window = face_window((height, width), face)
            if window is None or median <= 0:
                continue
            rows, cols, mask = window
            weight = float(mask.sum())
            if weight <= 0:
                continue
            region = luminance(srgb_decode(edit.image[rows, cols]))
            face_mean = float((region * mask).sum() / weight)
            gap = math.log2(median / max(face_mean, 1e-6))
            if gap > min_gap:
                lifts.append((rows, cols, mask, min(amount, gap)))
        if not lifts:
            return save_unchanged(input_path, out_dir)

        top = min(r.start for r, _, _, _ in lifts)
        bottom = max(r.stop for r, _, _, _ in lifts)
        left = min(c.start for _, c, _, _ in lifts)
        right = max(c.stop for _, c, _, _ in lifts)
        ev_map = np.zeros((bottom - top, right - left), dtype=np.float32)
        for rows, cols, mask, lift in lifts:
            part = ev_map[rows.start - top : rows.stop - top, cols.start - left : cols.stop - left]
            np.maximum(part, mask * np.float32(lift), out=part)

        linear = srgb_decode(edit.image[top:bottom, left:right])
        gain = np.exp2(ev_map)[:, :, None]
        headroom = 1.0 / np.maximum(linear.max(axis=2, keepdims=True), 1e-6)
        gain = np.minimum(gain, np.maximum(1.0, headroom))  # never push a pixel into clipping
        result = edit.image.copy()
        result[top:bottom, left:right] = srgb_encode(
            np.clip(linear * gain, 0.0, 1.0).astype(np.float32)
        )
        ctx.add_hint(
            f"face_light: lifted {len(lifts)} face(s) by up to +{max(x[3] for x in lifts):.1f} EV"
        )
        return save_edit(input_path, out_dir, result, edit)

"""`level` tool: straightens a tilted horizon (Hough lines) and crops away the borders."""

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from nightlab.tools.base import ToolContext, check_unknown_options, is_nan
from nightlab.tools.editio import save_array, save_unchanged
from nightlab.tools.imageio import Image3, read_icc_profile, read_image

DEFAULT_MAX_ANGLE = 5.0
DEFAULT_MIN_CONFIDENCE = 0.5
ANALYSIS_SIDE = 1000
#: Lines this close to the median angle (degrees) agree with it.
AGREEMENT = 0.7
#: Lines whose offsets differ by less than this fraction of the height form one group.
GROUP_FRACTION = 0.02
#: A second group covering more than this fraction of the best one means no dominant line.
DOMINANCE = 0.6
#: Tilts below this are not worth a resampling (degrees).
MIN_CORRECTION = 0.15


def line_angle(x1: float, y1: float, x2: float, y2: float) -> float:
    """Angle of a line in degrees, in (-90, 90], whichever end comes first."""
    angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
    if angle > 90:
        angle -= 180
    elif angle <= -90:
        angle += 180
    return angle


def _coverage(intervals: list[tuple[float, float]]) -> float:
    """Total length of the union of x intervals."""
    total, end = 0.0, -math.inf
    for left, right in sorted(intervals):
        if right > end:
            total += right - max(left, end)
            end = right
    return total


def estimate_tilt(image: Image3, max_angle: float) -> tuple[float, float] | None:
    """(tilt in degrees, confidence 0-1) of the dominant near-horizontal line, or None.

    Positive tilt means the line descends towards the right. Lines are found with Canny and
    probabilistic Hough on a reduced grey copy. The tilt is the length-weighted median angle
    of the lines within `max_angle`. The agreeing lines are grouped by their distance from
    each other (perpendicular to the tilt); the confidence is the horizontal extent covered by
    the best group relative to the image width. If a second group covers more than 60 % of
    that (parallel stripes, floorboards), there is no single dominant line and None is returned.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if gray.dtype == np.uint16:
        gray = (gray // 257).astype(np.uint8)
    scale = min(1.0, ANALYSIS_SIDE / max(gray.shape))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = gray.shape
    edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 2.0), 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        1,
        math.pi / 720,
        threshold=max(30, int(0.08 * width)),
        minLineLength=int(0.15 * width),
        maxLineGap=max(3, int(0.02 * width)),
    )
    if lines is None:
        return None
    segments = []
    for x1, y1, x2, y2 in lines[:, 0]:
        angle = line_angle(x1, y1, x2, y2)
        if abs(angle) <= max_angle:
            segments.append((angle, math.hypot(x2 - x1, y2 - y1), x1, y1, x2, y2))
    if not segments:
        return None
    order = sorted(segments)
    cumulative = np.cumsum([seg[1] for seg in order])
    median = order[int(np.searchsorted(cumulative, cumulative[-1] / 2))][0]
    slope = math.tan(math.radians(median))

    agreeing = []
    for angle, _, x1, y1, x2, y2 in segments:
        if abs(angle - median) <= AGREEMENT:
            offset = (y1 + y2) / 2 - slope * (x1 + x2) / 2
            agreeing.append((offset, (min(x1, x2), max(x1, x2))))
    agreeing.sort()
    tolerance = max(3.0, GROUP_FRACTION * height)
    groups: list[list[tuple[float, float]]] = []
    last = -math.inf
    for offset, interval in agreeing:
        if offset - last > tolerance:
            groups.append([])
        groups[-1].append(interval)
        last = offset
    coverage = sorted((_coverage(g) / width for g in groups), reverse=True)
    if len(coverage) > 1 and coverage[1] > DOMINANCE * coverage[0]:
        return None
    return median, min(1.0, coverage[0])


def rotate_and_crop(image: Image3, angle: float) -> Image3:
    """Rotate counter-clockwise by `angle` degrees and crop to the largest centred rectangle
    of the original aspect ratio that contains no border."""
    height, width = image.shape[:2]
    theta = math.radians(abs(angle))
    aspect = max(height / width, width / height)
    scale = 1.0 / (math.cos(theta) + math.sin(theta) * aspect)
    out_w, out_h = max(1, round(width * scale)), max(1, round(height * scale))
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1.0)
    matrix[0, 2] -= (width - out_w) / 2
    matrix[1, 2] -= (height - out_h) / 2
    rotated: Image3 = cv2.warpAffine(
        image, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


class LevelTool:
    name = "level"
    steps = frozenset({"crop"})
    accepts = frozenset({"tiff", "jpeg"})
    produces: str | None = None
    requires_packages: tuple[str, ...] = ()
    requires_programs: tuple[str, ...] = ()
    requires_models: tuple[str, ...] = ()

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(options, {"max_angle", "min_confidence"})
        if "max_angle" in options and not _between(options["max_angle"], 0, 15):
            errors.append("max_angle must be a number above 0 and at most 15 (degrees)")
        if "min_confidence" in options and not _between(options["min_confidence"], 0, 1):
            errors.append("min_confidence must be a number above 0 and at most 1")
        return errors

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        max_angle = float(ctx.options.get("max_angle", DEFAULT_MAX_ANGLE))
        min_confidence = float(ctx.options.get("min_confidence", DEFAULT_MIN_CONFIDENCE))
        image = read_image(input_path)
        found = estimate_tilt(image, max_angle)
        if found is None or found[1] < min_confidence:
            ctx.add_hint("horizon not detected")
            return save_unchanged(input_path, out_dir)
        angle = found[0]
        if abs(angle) < MIN_CORRECTION:
            return save_unchanged(input_path, out_dir)
        result = rotate_and_crop(image, angle)
        direction = "counter-clockwise" if angle > 0 else "clockwise"
        ctx.add_hint(f"level: rotated {abs(angle):.1f} degrees {direction} (levelled)")
        return save_array(input_path, out_dir, result, read_icc_profile(input_path))


def _between(value: Any, low: float, high: float) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int | float)
        and not is_nan(value)
        and low < value <= high
    )

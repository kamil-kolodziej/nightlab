"""`adjust` tool: deterministic global adjustments (exposure, white balance, tone, colour).

Exposure and white balance are gains in linear light, the tone controls are smooth
luminance-masked gains (hue is kept, the pixel is scaled), contrast is an S-curve on the
sRGB-encoded luminance, and saturation and vibrance scale the chroma in OkLCh. Values that
leave the gamut are scaled back along the pixel's own colour, never clipped per channel.
Work is done in horizontal strips, so memory stays small for big images.
"""

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from nightlab.tools.base import ToolContext, check_unknown_options, is_nan
from nightlab.tools.colour import F32, srgb_decode, srgb_encode
from nightlab.tools.editio import load_edit, save_edit, save_unchanged

#: Allowed range of every control.
PARAMETERS: dict[str, tuple[float, float]] = {
    "exposure_ev": (-2.0, 2.0),
    "temperature": (-1.0, 1.0),
    "tint": (-1.0, 1.0),
    "contrast": (-1.0, 1.0),
    "highlights": (-1.0, 1.0),
    "shadows": (-1.0, 1.0),
    "whites": (-1.0, 1.0),
    "blacks": (-1.0, 1.0),
    "saturation": (-1.0, 1.0),
    "vibrance": (-1.0, 1.0),
}

#: Strength of the controls: stops at full effect, or stops per unit of white balance.
TEMPERATURE_STOPS = 0.35
TINT_STOPS = 0.3
HIGHLIGHT_STOPS = 1.0
SHADOW_STOPS = 1.5
WHITES_STOPS = 0.6
BLACKS_STOPS = 1.0
#: Chroma at which vibrance has no effect any more (OkLCh chroma).
VIBRANCE_REFERENCE = 0.3
STRIP_PIXELS = 1 << 20
_EPS = 1e-6

_LUMA_RGB = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
# Ottosson's OkLab matrices (linear sRGB <-> LMS <-> Lab)
_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)
_M1_INV = np.linalg.inv(_M1).astype(np.float32)
_M2_INV = np.linalg.inv(_M2).astype(np.float32)
_M1_F = _M1.astype(np.float32)
_M2_F = _M2.astype(np.float32)


@dataclass(frozen=True)
class AdjustParams:
    exposure_ev: float = 0.0
    temperature: float = 0.0
    tint: float = 0.0
    contrast: float = 0.0
    highlights: float = 0.0
    shadows: float = 0.0
    whites: float = 0.0
    blacks: float = 0.0
    saturation: float = 0.0
    vibrance: float = 0.0

    def is_zero(self) -> bool:
        return all(getattr(self, f.name) == 0.0 for f in fields(self))

    def applied(self) -> dict[str, float]:
        """The controls that are not zero."""
        return {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) != 0}

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> "AdjustParams":
        return cls(**{name: float(options[name]) for name in PARAMETERS if name in options})


def _smoothstep(low: float, high: float, x: F32) -> F32:
    t = np.clip((x - low) / (high - low), 0.0, 1.0)
    return np.asarray(t * t * (3.0 - 2.0 * t), dtype=np.float32)


def _white_balance_gains(params: AdjustParams) -> F32:
    """RGB gains for exposure, temperature and tint; the luminance of white is kept by
    temperature and tint (they only change the balance)."""
    balance = np.array(
        [
            2.0 ** (TEMPERATURE_STOPS * params.temperature),
            2.0 ** (-TINT_STOPS * params.tint),
            2.0 ** (-TEMPERATURE_STOPS * params.temperature),
        ],
        dtype=np.float32,
    )
    balance /= float(balance @ _LUMA_RGB)
    return np.asarray(balance * np.float32(2.0**params.exposure_ev), dtype=np.float32)


def _contrast_curve(level: F32, amount: float) -> F32:
    """S-curve around mid grey on encoded luminance; monotonic for |amount| <= 1."""
    s_curve = level * level * (3.0 - 2.0 * level)
    return np.asarray(level + np.float32(amount) * (s_curve - level), dtype=np.float32)


def _tone(lin: F32, params: AdjustParams) -> F32:
    """Contrast and the four range controls, applied as a gain along each pixel's colour."""
    luma = lin @ _LUMA_RGB
    level = srgb_encode(np.clip(luma, 0.0, 1.0))
    stops = np.zeros_like(level)
    if params.highlights:
        stops += np.float32(params.highlights * HIGHLIGHT_STOPS) * _smoothstep(0.5, 1.0, level)
    if params.shadows:
        stops += np.float32(params.shadows * SHADOW_STOPS) * (1.0 - _smoothstep(0.0, 0.5, level))
    if params.whites:
        stops += np.float32(params.whites * WHITES_STOPS) * _smoothstep(0.7, 1.0, level)
    if params.blacks:
        stops += np.float32(params.blacks * BLACKS_STOPS) * (1.0 - _smoothstep(0.0, 0.25, level))
    target = luma
    if params.contrast:
        target = srgb_decode(_contrast_curve(level, params.contrast))
    target = target * np.exp2(stops)
    gain = target / np.maximum(luma, _EPS)
    return np.asarray(lin * gain[..., None], dtype=np.float32)


def _to_oklab(lin: F32) -> F32:
    lms = np.cbrt(lin @ _M1_F.T)
    return np.asarray(lms @ _M2_F.T, dtype=np.float32)


def _from_oklab(lab: F32) -> F32:
    lms = lab @ _M2_INV.T
    return np.asarray((lms * lms * lms) @ _M1_INV.T, dtype=np.float32)


def _colour(lin: F32, params: AdjustParams) -> F32:
    """Saturation and vibrance: scale the OkLCh chroma, keep lightness and hue."""
    lab = _to_oklab(lin)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    factor = np.full_like(chroma, 1.0 + params.saturation)
    if params.vibrance:
        factor = factor * (
            1.0 + np.float32(params.vibrance) * (1.0 - np.minimum(chroma / VIBRANCE_REFERENCE, 1.0))
        )
    factor = np.maximum(factor, 0.0)
    lab[..., 1] *= factor
    lab[..., 2] *= factor
    return _from_oklab(lab)


def _fit_gamut(lin: F32) -> F32:
    """Negative values to 0; pixels with a channel above 1 are scaled back along their colour."""
    lin = np.maximum(lin, 0.0)
    peak = lin.max(axis=-1, keepdims=True)
    return np.asarray(lin / np.maximum(peak, 1.0), dtype=np.float32)


def _adjust_strip(strip: F32, params: AdjustParams) -> F32:
    lin = srgb_decode(strip[..., ::-1])  # RGB, linear
    lin = lin * _white_balance_gains(params)
    if params.contrast or params.highlights or params.shadows or params.whites or params.blacks:
        lin = _tone(lin, params)
    if params.saturation or params.vibrance:
        lin = _colour(lin, params)
    encoded = srgb_encode(_fit_gamut(lin))
    return np.asarray(encoded[..., ::-1], dtype=np.float32)


def adjust_image(image: F32, params: AdjustParams, strip_pixels: int = STRIP_PIXELS) -> F32:
    """Adjust a BGR float32 image (sRGB-encoded, [0, 1]); the input is not modified."""
    if params.is_zero():
        return np.array(image, dtype=np.float32, copy=True)
    height, width = image.shape[:2]
    rows = max(1, strip_pixels // max(1, width))
    out = np.empty(image.shape, dtype=np.float32)
    for top in range(0, height, rows):
        out[top : top + rows] = _adjust_strip(image[top : top + rows], params)
    return out


def oklch_chroma(image: F32) -> float:
    """Mean OkLCh chroma of a BGR sRGB-encoded image (a measure of colourfulness)."""
    lab = _to_oklab(srgb_decode(image[..., ::-1]))
    return float(np.hypot(lab[..., 1], lab[..., 2]).mean())


#: The share of the brightest pixels that is used to estimate the white balance.
CAST_SHARE = 0.05
#: Below this linear luminance a pixel does not count as a white patch.
CAST_MIN_LIGHT = 0.15
#: The largest cast that is measured, in the units of the controls.
CAST_LIMIT = 0.6


def measure_cast(image: F32) -> tuple[float, float]:
    """The white balance of a photo: the temperature and the tint that would neutralise it.

    The brightest pixels (the white patch) are averaged in linear light; when there are none
    bright enough, the mean of the whole picture is used instead. The values are in the units
    of the `temperature` and `tint` controls, so a negative temperature means that the photo is
    too warm and that cooling it by that much would neutralise it.
    """
    linear = srgb_decode(image[..., ::-1])
    luma = linear @ _LUMA_RGB
    share = max(1, int(luma.size * CAST_SHARE))
    threshold = float(np.partition(luma.ravel(), -share)[-share])
    patch = linear[luma >= threshold] if threshold >= CAST_MIN_LIGHT else linear.reshape(-1, 3)
    red, green, blue = (max(float(v), 1e-4) for v in patch.mean(axis=0))
    temperature = math.log2(blue / red) / (2.0 * TEMPERATURE_STOPS)
    tint = (2.0 * math.log2(green) - math.log2(red) - math.log2(blue)) / (2.0 * TINT_STOPS)
    return (
        max(-CAST_LIMIT, min(CAST_LIMIT, temperature)),
        max(-CAST_LIMIT, min(CAST_LIMIT, tint)),
    )


def _is_number(value: Any, low: float, high: float) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int | float)
        and not is_nan(value)
        and low <= value <= high
    )


class AdjustTool:
    name = "adjust"
    steps = frozenset({"develop", "local", "style", "retouch"})
    accepts = frozenset({"tiff", "jpeg"})
    produces: str | None = None

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(options, [*PARAMETERS, "skin_guard"])
        for name, (low, high) in PARAMETERS.items():
            if name in options and not _is_number(options[name], low, high):
                errors.append(f"{name} must be a number from {low:g} to {high:g}")
        if not isinstance(options.get("skin_guard", False), bool):
            errors.append("skin_guard must be true or false")
        return errors

    def requirements_for(self, options: dict[str, Any]) -> dict[str, tuple[str, ...]]:
        return {"models": ("yunet",)} if options.get("skin_guard", False) is True else {}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        params = AdjustParams.from_options(ctx.options)
        return self.apply(input_path, out_dir, params, ctx)

    def apply(
        self, input_path: Path, out_dir: Path, params: AdjustParams, ctx: ToolContext
    ) -> Path:
        """Adjust a file with `params`; a file with nothing to adjust is copied unchanged."""
        guarded = ctx.options.get("skin_guard", False) is True
        if params.is_zero() and not guarded:
            return save_unchanged(input_path, out_dir)
        edit = load_edit(input_path)
        if guarded:
            from nightlab.tools.skin import guard_edit  # skin builds on this module

            params, result = guard_edit(edit.image, params, ctx, ctx.skin)
            if params.is_zero() and not ctx.applied.get("skin_guard", {}).get("corrections"):
                return save_unchanged(input_path, out_dir)
        else:
            result = adjust_image(edit.image, params)
        ctx.add_applied(params.applied())
        return save_edit(input_path, out_dir, result, edit)

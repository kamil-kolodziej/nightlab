"""AI raw denoise (RawNIND UtNet2 and Okeinla NAFNet models, ONNX on the CPU).

The Bayer variant works on the CFA before demosaicing and follows the model contract
(`bayer_v1`) that darktable's `restore_raw_bayer` implements: per-site black level and range,
packing of each 2x2 block into the planes R, G1, G2, B starting at the red site (whatever
the sensor's own order), 512 px tiles with an overlap of 32 packed pixels and mirror padding
inside the red-aligned image, a per-tile scalar gain match of the model output, re-mosaicing
to the CFA (each sensor site takes its own channel) and a strength blend with the original.
The linear variant (sensors without a Bayer filter) denoises a demosaiced image in linear
Rec.2020 with the same tiling and a scalar gain match.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray

from nightlab.tools.base import PhotoError
from nightlab.tools.tiling import blend_tiles, mirror_in_range, mirror_index

U16 = NDArray[Any]
F32 = NDArray[Any]

TILE = 512
#: The AI denoisers hold several full-size float arrays: at peak about 65 bytes per pixel for a
#: Bayer raw (with detail recovery), 85 for the linear variant and up to 110 for `nafnet` (with
#: its shadow boost). Larger images are not given to them.
AI_MAX_PIXELS = 60_000_000
#: A tile whose rescaled model output exceeds this (the input lies in 0..1) is rejected.
GAIN_SANITY = 1e3
#: Tiles whose mean input (normalised, black removed) is below this are not denoised.
MEAN_FLOOR = 5e-4
#: Share of the original detail added back where the denoised image has structure.
DEFAULT_RECOVERY = 1.0
#: Structure (gradient strength in units of the removed noise) from which detail comes back,
#: and from which it comes back completely. Measured on real ISO 2500 raw files.
STRUCTURE_LOW = 0.5
STRUCTURE_HIGH = 2.0
#: Original sites within this share of the range below white count as clipped.
CLIP_MARGIN = 0.002
#: Overlap in packed (half-resolution) pixels for the Bayer variant, sensor pixels for linear.
OVERLAP = 32

#: sRGB primaries to Rec.2020 primaries, both linear (the linear variant's input space).
_SRGB_TO_REC2020 = np.array(
    [
        [0.6274039, 0.3292830, 0.0433131],
        [0.0690973, 0.9195404, 0.0113623],
        [0.0163914, 0.0880133, 0.8955953],
    ],
    dtype=np.float32,
)
_REC2020_TO_SRGB = np.linalg.inv(_SRGB_TO_REC2020.astype(np.float64)).astype(np.float32)


class ModelOutputError(PhotoError):
    """A denoise model produced NaN or infinite values."""


class TooLargeForModel(PhotoError):
    """The image has more pixels than the AI denoisers are given."""


def check_ai_size(width: int, height: int, what: str) -> None:
    """Raise `TooLargeForModel` for an image above `AI_MAX_PIXELS`."""
    if width * height > AI_MAX_PIXELS:
        raise TooLargeForModel(
            f"{what} has {width * height / 1e6:.0f} MP; the AI denoise handles at most "
            f"{AI_MAX_PIXELS / 1e6:.0f} MP (up to about 120 bytes of memory per pixel)"
        )


class ModelFiles(NamedTuple):
    """Catalogue name of a raw denoise model and the file names of its variants."""

    catalogue: str
    bayer: str
    linear: str | None


MODELS: dict[str, ModelFiles] = {
    "nind": ModelFiles("rawdenoise-nind", "model_bayer.onnx", "model_linear.onnx"),
    "okeinla": ModelFiles("rawdenoise-okeinla", "model_bayer.onnx", None),
}

#: Upper ISO bound -> default strength; above the last bound the last strength applies.
DEFAULT_STRENGTH_TABLE: dict[int, float] = {3200: 1.0, 6400: 0.9, 12800: 0.8, 25600: 0.7}


@dataclass(frozen=True)
class BayerInfo:
    """The CFA of a sensor: channel (0 = R, 1 = G, 2 = B) at each position of the 2x2 block,
    black level per site (index `row parity * 2 + column parity`) and the white level."""

    pattern: tuple[tuple[int, int], tuple[int, int]]
    black: tuple[float, float, float, float]
    white: float


# ------------------------------------------------------------------------- metadata
def bayer_info(raw: Any) -> BayerInfo | None:
    """Describe the sensor of an open `rawpy` file, or None if it is not a plain Bayer RGB
    sensor (X-Trans, Foveon, CMYG, ... use the linear variant)."""
    try:
        colors = np.asarray(raw.raw_colors_visible)
        description = bytes(raw.color_desc)
        black_levels = [float(v) for v in raw.black_level_per_channel]
        white = float(raw.white_level)
    except (AttributeError, TypeError, ValueError, RuntimeError):  # RuntimeError: not flat
        return None
    if white <= 0:
        return None
    if colors.ndim != 2 or min(colors.shape) < 2 or len(black_levels) < 4:
        return None
    block = colors[:2, :2]
    repeated = np.tile(block, (-(-colors.shape[0] // 2), -(-colors.shape[1] // 2)))
    if not np.array_equal(colors, repeated[: colors.shape[0], : colors.shape[1]]):
        return None
    letters = {ord("R"): 0, ord("G"): 1, ord("B"): 2}
    try:
        pattern = tuple(
            tuple(letters[description[int(block[r, c])]] for c in range(2)) for r in range(2)
        )
    except (KeyError, IndexError):
        return None
    flat = sorted(v for row in pattern for v in row)
    if flat != [0, 1, 1, 2]:
        return None
    black = tuple(black_levels[int(block[r, c])] for r in range(2) for c in range(2))
    return BayerInfo(pattern, black, white)  # type: ignore[arg-type]


# ----------------------------------------------------------------------- strength
def default_strength(iso: int | None, table: Mapping[int, float] | None = None) -> float:
    """The blend strength for an ISO: full strength for low ISO, a little less at very high
    ISO where the models tend to over-smooth. Unknown ISO: full strength."""
    if iso is None:
        return 1.0
    bounds = DEFAULT_STRENGTH_TABLE if table is None else table
    ordered = sorted(bounds.items())
    for limit, value in ordered:
        if iso <= limit:
            return float(value)
    return float(ordered[-1][1]) if iso > ordered[0][0] else 1.0


def resolve_strength(option: Any, iso: int | None) -> float:
    """`denoise_strength`: absent (ISO table), a number, or a table of ISO bounds."""
    if option is None:
        return default_strength(iso)
    if isinstance(option, Mapping):
        return default_strength(iso, {int(k): float(v) for k, v in option.items()})
    return float(option)


# --------------------------------------------------------------------- bayer path
def _red_origin(pattern: tuple[tuple[int, int], tuple[int, int]]) -> tuple[int, int]:
    for y in range(2):
        for x in range(2):
            if pattern[y][x] == 0:
                return y, x
    raise ValueError("the pattern has no red site")


def _site_levels(info: BayerInfo) -> tuple[list[float], list[float]]:
    black = list(info.black)
    span = [info.white - b if info.white - b > 0 else 1.0 for b in black]
    return black, span


def _normalised(cfa: Any, info: BayerInfo) -> F32:
    """The CFA as float with the per-site black level removed and divided by the range."""
    norm = np.array(cfa, dtype=np.float32)
    black, span = _site_levels(info)
    for row in range(2):
        for col in range(2):
            site = norm[row::2, col::2]
            site -= np.float32(black[row * 2 + col])
            site /= np.float32(span[row * 2 + col])
    return norm


def _pack(norm: F32, rows: Any, cols: Any) -> F32:
    """The four half-resolution planes R, G1, G2, B of a mirror-padded sensor window."""
    block = norm[rows[:, None], cols[None, :]]
    return np.stack(
        [block[0::2, 0::2], block[0::2, 1::2], block[1::2, 0::2], block[1::2, 1::2]]
    ).astype(np.float32)


def _upsampled_input(packed: F32, channels: tuple[int, int, int, int]) -> F32:
    """The input as a 3-channel full-resolution image without any model (nearest neighbour)."""
    planes = [packed[channels.index(0)], (packed[1] + packed[2]) / 2, packed[channels.index(2)]]
    return np.stack([np.repeat(np.repeat(p, 2, 0), 2, 1) for p in planes]).astype(np.float32)


def _match_gain_bayer(packed: F32, out: F32, channels: tuple[int, int, int, int]) -> F32:
    """Scale the model output so its mean equals the input's mean, averaged per colour (the
    input has two green planes, the output one).

    The output scale of the model is arbitrary and, for some models (Okeinla), negative. A
    tile whose input mean is below a floor (black, mostly noise: its sign and size say
    nothing) or whose output mean is zero gives no usable gain; such a tile is returned as the
    plain upsampled input, that is not denoised.
    """
    sums = [0.0, 0.0, 0.0]
    planes = [0, 0, 0]
    for plane, channel in zip(packed, channels, strict=True):
        sums[channel] += float(plane.sum(dtype=np.float64))
        planes[channel] += 1
    per_plane = packed.shape[1] * packed.shape[2]
    in_mean = sum(sums[c] / (planes[c] * per_plane) for c in range(3) if planes[c]) / 3.0
    out_mean = float(out.mean(dtype=np.float64))
    if in_mean < MEAN_FLOOR or abs(out_mean) <= 1e-6 * abs(in_mean):
        return _upsampled_input(packed, channels)
    scaled = np.asarray(out * np.float32(in_mean / out_mean), dtype=np.float32)
    if not np.isfinite(scaled).all() or float(np.abs(scaled).max()) > GAIN_SANITY:
        return _upsampled_input(packed, channels)
    return scaled


def infer(session: Any, tile: F32) -> F32:
    """Run a one-input model on a tile (C, H, W); the first output without the batch axis."""
    name = session.get_inputs()[0].name
    result = np.asarray(session.run(None, {name: tile[None]})[0], dtype=np.float32)
    if not np.isfinite(result).all():
        raise ModelOutputError("the denoise model returned values that are not finite")
    return np.asarray(result[0], dtype=np.float32)


def denoise_bayer(
    cfa: Any,
    info: BayerInfo,
    session: Any,
    strength: float = 1.0,
    tile: int = TILE,
    overlap: int = OVERLAP,
    recovery: float = DEFAULT_RECOVERY,
) -> U16:
    """Denoise a Bayer CFA (raw units, 2-D) and return it in the same units as uint16.

    `strength` blends the model output with the original (0 = untouched, 1 = model only).
    The rows and columns outside the red-aligned working area keep their original values.
    """
    if tile < 4 * overlap:
        raise ValueError(f"tile {tile} is too small for an overlap of {overlap} (need >= 4x)")
    alpha = float(min(1.0, max(0.0, strength)))
    height, width = cfa.shape
    result = np.clip(np.asarray(cfa, dtype=np.float32), 0.0, info.white)
    y0, x0 = _red_origin(info.pattern)
    half_h, half_w = (height - y0) // 2, (width - x0) // 2
    if alpha > 0.0 and half_h > 0 and half_w > 0:
        norm = _normalised(cfa, info)
        low_y, high_y = y0, height - ((height - y0) & 1)
        low_x, high_x = x0, width - ((width - x0) & 1)
        channels = (
            info.pattern[y0 & 1][x0 & 1],
            info.pattern[y0 & 1][(x0 + 1) & 1],
            info.pattern[(y0 + 1) & 1][x0 & 1],
            info.pattern[(y0 + 1) & 1][(x0 + 1) & 1],
        )

        def produce(py: int, px: int) -> F32:
            rows = mirror_in_range(y0 + 2 * (py - overlap) + np.arange(2 * tile), low_y, high_y)
            cols = mirror_in_range(x0 + 2 * (px - overlap) + np.arange(2 * tile), low_x, high_x)
            packed = _pack(norm, rows, cols)
            return _match_gain_bayer(packed, infer(session, packed), channels)

        rgb = blend_tiles((3, 2 * half_h, 2 * half_w), tile, overlap, 2, produce)
        del norm
        _remosaic(result, rgb, info, alpha, y0, x0, recovery)
    return np.rint(result).astype(np.uint16)


def _remosaic(
    result: F32, rgb: F32, info: BayerInfo, alpha: float, y0: int, x0: int, recovery: float
) -> None:
    """Write the denoised channels back into the CFA, blended with what was there.

    Where the denoised image shows real structure the original detail is added back
    (`recovery`), and sites that were clipped in the original keep their original value so
    that the raw converter still sees the clipping.
    """
    black, span = _site_levels(info)
    area = result[y0 : y0 + rgb.shape[1], x0 : x0 + rgb.shape[2]]
    original = np.array(area, dtype=np.float32, copy=True)
    for dr in range(2):
        for dc in range(2):
            channel = info.pattern[(y0 + dr) & 1][(x0 + dc) & 1]
            site = (((y0 + dr) & 1) << 1) | ((x0 + dc) & 1)
            area[dr::2, dc::2] = rgb[channel][dr::2, dc::2] * np.float32(span[site]) + np.float32(
                black[site]
            )
    if recovery > 0:
        area[...] = _recover_detail(original, area, recovery)
    area[...] = np.float32(alpha) * area + np.float32(1.0 - alpha) * original
    np.clip(area, 0.0, info.white, out=area)
    clipped = original >= info.white - CLIP_MARGIN * float(max(span))
    if clipped.any():
        grown = cv2.dilate(clipped.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        area[grown] = original[grown]


def _recover_detail(original: F32, denoised: F32, amount: float) -> F32:
    """Add the original's fine detail back where the denoised image has structure.

    The model smooths what it takes for noise; on a noisy photo that includes real detail.
    Structure is measured on the denoised image (gradient strength relative to the noise
    that was removed); flat areas keep the denoised values, edges and textures regain the
    original ones, in proportion to `amount`.
    """
    removed = original - denoised
    noise = 1.4826 * float(np.median(np.abs(removed - np.median(removed)))) + 1e-6
    smooth = cv2.blur(denoised, (2, 2))  # one value per 2x2 block, whatever the colours
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    structure = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 2.0) / noise
    t = np.clip((structure - STRUCTURE_LOW) / (STRUCTURE_HIGH - STRUCTURE_LOW), 0.0, 1.0)
    weight = np.float32(amount) * (t * t * (3.0 - 2.0 * t))
    return np.asarray(denoised + weight * removed, dtype=np.float32)


# -------------------------------------------------------------------- linear path
def denoise_linear(
    image: F32,
    session: Any,
    strength: float = 1.0,
    tile: int = TILE,
    overlap: int = OVERLAP,
) -> F32:
    """Denoise a demosaiced linear image (BGR float32, sRGB primaries) with the linear
    variant: the model works in linear Rec.2020; the result is converted back."""
    if tile < 4 * overlap:
        raise ValueError(f"tile {tile} is too small for an overlap of {overlap} (need >= 4x)")
    alpha = float(min(1.0, max(0.0, strength)))
    if alpha == 0.0:
        return np.array(image, dtype=np.float32, copy=True)
    height, width = image.shape[:2]
    rec2020 = np.ascontiguousarray(
        (image[..., ::-1] @ _SRGB_TO_REC2020.T).transpose(2, 0, 1), dtype=np.float32
    )

    def produce(y0: int, x0: int) -> F32:
        rows = mirror_index(np.arange(y0 - overlap, y0 - overlap + tile), height)
        cols = mirror_index(np.arange(x0 - overlap, x0 - overlap + tile), width)
        window = rec2020[:, rows[:, None], cols[None, :]]
        out = infer(session, window)
        in_mean = float(window.mean(dtype=np.float64))
        out_mean = float(out.mean(dtype=np.float64))
        if in_mean < MEAN_FLOOR or abs(out_mean) <= 1e-8:  # no usable gain: leave it alone
            return np.asarray(window, dtype=np.float32)
        scaled = np.asarray(out * np.float32(in_mean / out_mean), dtype=np.float32)
        if not np.isfinite(scaled).all() or float(np.abs(scaled).max()) > GAIN_SANITY:
            return np.asarray(window, dtype=np.float32)
        return scaled

    blended = blend_tiles((3, height, width), tile, overlap, 1, produce)
    srgb = blended.transpose(1, 2, 0) @ _REC2020_TO_SRGB.T
    denoised = np.maximum(srgb[..., ::-1], 0.0).astype(np.float32)
    if alpha == 1.0:
        return denoised
    return np.asarray(alpha * denoised + (1.0 - alpha) * image, dtype=np.float32)

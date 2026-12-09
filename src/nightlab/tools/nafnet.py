"""`nafnet` tool: RGB denoise with NAFNet (SIDD weights, ONNX on the CPU).

Follows the RGB contract of darktable's `restore_rgb`: the model sees planar sRGB-encoded RGB
in 768 px tiles with an overlap of 64 px and mirror padding; images with large deep-shadow
areas go through a square-root boost in linear light first, which is undone afterwards.
"""

from pathlib import Path
from typing import Any

import numpy as np

from nightlab.onnx_runtime import get_session
from nightlab.tools.base import ToolContext, check_number, check_unknown_options
from nightlab.tools.colour import F32, srgb_decode, srgb_encode
from nightlab.tools.editio import load_edit, save_edit, save_unchanged
from nightlab.tools.rawdenoise import check_ai_size, infer
from nightlab.tools.tiling import blend_tiles, mirror_index

MODEL = "denoise-nafnet"
MEMBER = "model.onnx"
DEFAULT_TILE = 768
DEFAULT_OVERLAP = 64
#: Read at call time (tests make them small).
TILE = DEFAULT_TILE
OVERLAP = DEFAULT_OVERLAP
#: The boost is used when at least this share of the sampled pixels is darker than the
#: threshold (linear luminance).
SHADOW_THRESHOLD = 0.005
SHADOW_FRACTION = 0.10
SAMPLE_STRIDE = 16


def has_deep_shadows(image: F32) -> bool:
    """Does a large part of the image (BGR, sRGB-encoded) sit in near-black shadows?"""
    sample = srgb_decode(image[::SAMPLE_STRIDE, ::SAMPLE_STRIDE, ::-1])
    luminance = sample @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    return bool(luminance.size and (luminance < SHADOW_THRESHOLD).mean() >= SHADOW_FRACTION)


def denoise_rgb(image: F32, session: Any, strength: float = 1.0, boost: bool | None = None) -> F32:
    """Denoise a BGR float32 image (sRGB-encoded, [0, 1]); `strength` blends with the original."""
    alpha = float(min(1.0, max(0.0, strength)))
    if alpha == 0.0:
        return np.array(image, dtype=np.float32, copy=True)
    height, width = image.shape[:2]
    if boost is None:
        boost = has_deep_shadows(image)
    rgb = image[..., ::-1]
    if boost:
        fed = srgb_encode(np.minimum(np.sqrt(srgb_decode(rgb)), 1.0))
    else:
        fed = np.clip(rgb, 0.0, 1.0)
    planar = np.ascontiguousarray(fed.transpose(2, 0, 1), dtype=np.float32)
    tile, overlap = TILE, OVERLAP

    def produce(y0: int, x0: int) -> F32:
        rows = mirror_index(np.arange(y0 - overlap, y0 - overlap + tile), height)
        cols = mirror_index(np.arange(x0 - overlap, x0 - overlap + tile), width)
        return infer(session, planar[:, rows[:, None], cols[None, :]])

    out = np.clip(blend_tiles((3, height, width), tile, overlap, 1, produce), 0.0, 1.0)
    if boost:
        out = srgb_encode(np.clip(srgb_decode(out) ** 2, 0.0, 1.0))
    denoised = np.ascontiguousarray(out.transpose(1, 2, 0)[..., ::-1], dtype=np.float32)
    if alpha == 1.0:
        return denoised
    return np.asarray(alpha * denoised + (1.0 - alpha) * image, dtype=np.float32)


class NafnetTool:
    name = "nafnet"
    steps = frozenset({"develop"})
    accepts = frozenset({"tiff", "jpeg"})
    produces: str | None = None
    requires_packages = ("onnxruntime",)
    requires_programs: tuple[str, ...] = ()
    requires_models = (MODEL,)

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return [
            *check_unknown_options(options, {"strength"}),
            *check_number(options, "strength", 0, 1),
        ]

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        strength = float(ctx.options.get("strength", 1.0))
        if strength <= 0:
            return save_unchanged(input_path, out_dir)
        edit = load_edit(input_path)
        check_ai_size(edit.image.shape[1], edit.image.shape[0], input_path.name)
        boost = has_deep_shadows(edit.image)
        result = denoise_rgb(edit.image, get_session(MODEL, MEMBER), strength, boost)
        ctx.add_applied({"strength": strength, "shadow_boost": boost})
        return save_edit(input_path, out_dir, result, edit)

"""Synthetic Bayer data and fake raw denoise models (the real tiles are 512 px; tests may
use smaller ones)."""

from typing import Any

import numpy as np

from nightlab.tools.rawdenoise import BayerInfo
from tests.onnx_fakes import FakeSession

#: Channel (0 = R, 1 = G, 2 = B) of each position of the 2x2 CFA block, by name.
PATTERNS: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
    "RGGB": ((0, 1), (1, 2)),
    "BGGR": ((2, 1), (1, 0)),
    "GRBG": ((1, 0), (2, 1)),
    "GBRG": ((1, 2), (0, 1)),
}
BLACK = (510.0, 512.0, 514.0, 516.0)  # by site (row parity, column parity)
WHITE = 16383.0


def info(name: str = "RGGB", black: tuple[float, ...] = BLACK, white: float = WHITE) -> BayerInfo:
    return BayerInfo(PATTERNS[name], black, white)  # type: ignore[arg-type]


def channel_map(height: int, width: int, name: str) -> Any:
    pattern = np.array(PATTERNS[name])
    rows = np.arange(height)[:, None] & 1
    cols = np.arange(width)[None, :] & 1
    return pattern[rows, cols]


def make_cfa(
    height: int,
    width: int,
    name: str = "RGGB",
    values: tuple[float, float, float] = (0.7, 0.4, 0.2),
    black: tuple[float, ...] = BLACK,
    white: float = WHITE,
    noise: float = 0.0,
    seed: int = 0,
) -> Any:
    """A CFA (uint16) of a flat scene: `values` are the normalised levels of R, G and B."""
    channels = channel_map(height, width, name)
    site = ((np.arange(height)[:, None] & 1) << 1) | (np.arange(width)[None, :] & 1)
    black_arr = np.array(black, dtype=np.float32)[site]
    level = np.array(values, dtype=np.float32)[channels]
    if noise:
        rng = np.random.default_rng(seed)
        level = level + rng.normal(0, noise, level.shape).astype(np.float32)
    raw = black_arr + level * (white - black_arr)
    return np.clip(np.rint(raw), 0, 65535).astype(np.uint16)


def upsampling_model(scale: float = 1.0, calls: list[Any] | None = None) -> FakeSession:
    """A bayer model that is a perfect demosaicer of a flat scene: every output channel is
    the nearest-neighbour upsampling of the packed R, G (mean of both) or B plane, times
    `scale` (the real model's output scale is arbitrary)."""

    def compute(feeds: Any) -> list[Any]:
        packed = feeds["input"][0]
        if calls is not None:
            calls.append(packed.copy())
        planes = [packed[0], (packed[1] + packed[2]) / 2, packed[3]]
        out = np.stack([np.repeat(np.repeat(p, 2, 0), 2, 1) for p in planes]) * np.float32(scale)
        return [out[None].astype(np.float32)]

    return FakeSession(compute, "input", (1, 4, 512, 512), output_shapes=[(1, 3, 1024, 1024)])


def smoothing_model() -> FakeSession:
    """A 'denoiser' that replaces every channel by its mean over the tile (removes all noise)."""

    def compute(feeds: Any) -> list[Any]:
        packed = feeds["input"][0]
        height = packed.shape[1] * 2
        planes = [packed[0].mean(), (packed[1].mean() + packed[2].mean()) / 2, packed[3].mean()]
        out = np.stack([np.full((height, height), p, np.float32) for p in planes])
        return [out[None]]

    return FakeSession(compute, "input", (1, 4, 512, 512), output_shapes=[(1, 3, 1024, 1024)])


def linear_model(scale: float = 1.0) -> FakeSession:
    """A linear-variant model that returns its input times `scale`."""

    def compute(feeds: Any) -> list[Any]:
        return [(feeds["input"] * np.float32(scale)).astype(np.float32)]

    return FakeSession(compute, "input", (1, 3, 512, 512), output_shapes=[(1, 3, 512, 512)])


def exact_model() -> FakeSession:
    """A model that returns the mosaic exactly as a perfect demosaicer would: at every sensor
    site the channel of that site carries the site's own value, elsewhere the neighbours' mean.
    Any misplacement of tiles, planes or output channels shows up as lost detail."""

    def compute(feeds: Any) -> list[Any]:
        r, g1, g2, b = feeds["input"][0]
        size = r.shape[0] * 2
        out = np.zeros((3, size, size), dtype=np.float32)
        green_mean = (g1 + g2) / 2
        out[0] = np.repeat(np.repeat(r, 2, 0), 2, 1)  # R plane is exact at its own site
        out[2] = np.repeat(np.repeat(b, 2, 0), 2, 1)
        out[1] = np.repeat(np.repeat(green_mean, 2, 0), 2, 1)
        out[1][0::2, 1::2] = g1
        out[1][1::2, 0::2] = g2
        return [out[None]]

    return FakeSession(compute, "input", (1, 4, 512, 512), output_shapes=[(1, 3, 1024, 1024)])


def blurring_model(sigma: float = 1.5) -> FakeSession:
    """A 'denoiser' that low-passes every packed plane (removes noise, softens edges)."""
    import cv2

    def compute(feeds: Any) -> list[Any]:
        planes = [cv2.GaussianBlur(p, (0, 0), sigma) for p in feeds["input"][0]]
        red, green, blue = planes[0], (planes[1] + planes[2]) / 2, planes[3]
        out = np.stack([np.repeat(np.repeat(p, 2, 0), 2, 1) for p in (red, green, blue)])
        return [out[None].astype(np.float32)]

    return FakeSession(compute, "input", (1, 4, 512, 512), output_shapes=[(1, 3, 1024, 1024)])


def nan_model() -> FakeSession:
    def compute(feeds: Any) -> list[Any]:
        size = feeds["input"].shape[2] * 2
        return [np.full((1, 3, size, size), np.nan, dtype=np.float32)]

    return FakeSession(compute, "input", (1, 4, 512, 512), output_shapes=[(1, 3, 1024, 1024)])

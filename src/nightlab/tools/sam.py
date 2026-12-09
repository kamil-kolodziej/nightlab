"""SAM 2.1 (Hiera small, ONNX on the CPU): masks from a box or point prompt.

Follows darktable's `segmentation.c`: the image is resized (pixel-centre bilinear) so its
long side is 1024, normalised with the ImageNet statistics on a 0-255 scale and padded with
zeros at the bottom and right; the encoder's three outputs are routed to the decoder by
name; a box is two corner points (labels 2 and 3), a padding point (0, 0) with label -1 is
always appended, the previous-mask input is empty; the most confident of the three masks
is taken, its logits (256 x 256, covering the padded square) are mapped back to the image
with the same pixel-centre convention, and a sigmoid gives probabilities.
"""

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from nightlab.onnx_runtime import get_session

F32 = NDArray[Any]

MODEL = "sam21-small"
INPUT_SIDE = 1024
MASK_SIDE = 256
IMAGENET_MEAN = (123.675, 116.28, 103.53)
IMAGENET_STD = (58.395, 57.12, 57.375)
_PROMPT_INPUTS = frozenset({"point_coords", "point_labels", "mask_input", "has_mask_input"})


class SamSegmenter:
    """Encode an image once, then ask for masks."""

    def __init__(self, encoder: Any, decoder: Any) -> None:
        self._encoder = encoder
        self._decoder = decoder
        self._features: dict[str, F32] | None = None
        self._scale = 1.0
        self._size = (0, 0)

    def encode(self, rgb: NDArray[Any]) -> None:
        """Run the image encoder on an RGB uint8 image (a new image replaces the old one)."""
        height, width = rgb.shape[:2]
        scale = INPUT_SIDE / max(height, width)
        new_w = min(int(width * scale + 0.5), INPUT_SIDE)
        new_h = min(int(height * scale + 0.5), INPUT_SIDE)
        resized = cv2.resize(rgb.astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        normalised = (resized - np.array(IMAGENET_MEAN, np.float32)) / np.array(
            IMAGENET_STD, np.float32
        )
        tensor = np.zeros((1, 3, INPUT_SIDE, INPUT_SIDE), dtype=np.float32)
        tensor[0, :, :new_h, :new_w] = normalised.transpose(2, 0, 1)
        outputs = self._encoder.run(None, {self._encoder.get_inputs()[0].name: tensor})
        names = [meta.name for meta in self._encoder.get_outputs()]
        self._features = {
            name: np.asarray(value, dtype=np.float32)
            for name, value in zip(names, outputs, strict=True)
        }
        self._scale = scale
        self._size = (height, width)

    def box_mask(self, box: tuple[float, float, float, float]) -> F32:
        """Probability mask of the object in `box` = (x0, y0, x1, y1) in image pixels."""
        if self._features is None:
            raise RuntimeError("encode() an image before asking for a mask")
        height, width = self._size
        x0, y0, x1, y1 = box
        corners = [
            (min(max(x0, 0.0), width), min(max(y0, 0.0), height)),
            (min(max(x1, 0.0), width), min(max(y1, 0.0), height)),
        ]
        if corners[1][0] - corners[0][0] < 1.0 or corners[1][1] - corners[0][1] < 1.0:
            # clamping a box that lies beyond the image squashes it onto the edge or a corner;
            # the model would answer such a prompt with a mask that covers nothing
            raise ValueError(
                f"the box {tuple(round(v) for v in box)} lies outside the image "
                f"({width} x {height} pixels)"
            )
        return self._decode(corners, [2.0, 3.0])

    def point_mask(
        self,
        foreground: Sequence[tuple[float, float]],
        background: Sequence[tuple[float, float]] = (),
    ) -> F32:
        """Probability mask of the object at the foreground points (background points exclude)."""
        points = [*foreground, *background]
        labels = [1.0] * len(foreground) + [0.0] * len(background)
        return self._decode(points, labels)

    def _decode(self, points: Sequence[tuple[float, float]], labels: list[float]) -> F32:
        if self._features is None:
            raise RuntimeError("encode() an image before asking for a mask")
        coords = [(x * self._scale, y * self._scale) for x, y in points] + [(0.0, 0.0)]
        feeds: dict[str, Any] = self._route()
        feeds["point_coords"] = np.array([coords], dtype=np.float32)
        feeds["point_labels"] = np.array([[*labels, -1.0]], dtype=np.float32)
        feeds["mask_input"] = np.zeros((1, 1, MASK_SIDE, MASK_SIDE), dtype=np.float32)
        feeds["has_mask_input"] = np.zeros((1,), dtype=np.float32)
        masks, scores = self._decoder.run(None, feeds)[:2]
        best = int(np.argmax(np.asarray(scores)[0]))
        return self._to_image(np.asarray(masks, dtype=np.float32)[0, best])

    def _route(self) -> dict[str, Any]:
        """Decoder inputs for the encoder's outputs, matched by name."""
        assert self._features is not None
        names = [
            meta.name for meta in self._decoder.get_inputs() if meta.name not in _PROMPT_INPUTS
        ]
        available = dict(self._features)
        feeds: dict[str, Any] = {}
        for name in names:
            match = (
                name
                if name in available
                else next((k for k in available if name in k or k in name), None)
            )
            if match is None:
                raise RuntimeError(f"no encoder output for the decoder input {name!r}")
            feeds[name] = available.pop(match)
        return feeds

    def _to_image(self, logits: F32) -> F32:
        """Map the mask logits back onto the image and turn them into probabilities."""
        height, width = self._size
        side = logits.shape[0]
        scale = self._scale * side / INPUT_SIDE
        valid_w = min(int(width * scale + 0.5), side)
        valid_h = min(int(height * scale + 0.5), side)
        xs = np.clip((np.arange(width, dtype=np.float32) + 0.5) * scale - 0.5, 0, valid_w - 1)
        ys = np.clip((np.arange(height, dtype=np.float32) + 0.5) * scale - 0.5, 0, valid_h - 1)
        grid_x, grid_y = np.meshgrid(xs, ys)
        mapped = cv2.remap(logits, grid_x, grid_y, interpolation=cv2.INTER_LINEAR)
        probability = 1.0 / (1.0 + np.exp(-np.clip(mapped, -30.0, 30.0)))
        return np.asarray(probability, dtype=np.float32)


def sam_from_models() -> SamSegmenter:
    """A segmenter on the downloaded `sam21-small` model."""
    return SamSegmenter(get_session(MODEL, "encoder.onnx"), get_session(MODEL, "decoder.onnx"))

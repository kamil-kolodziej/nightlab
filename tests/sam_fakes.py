"""Fake SAM 2.1 encoder and decoder sessions with the real tensor shapes."""

from typing import Any

import numpy as np

from tests.onnx_fakes import FakeSession, _Meta


class FakeEncoder(FakeSession):
    """`image [1,3,1024,1024]` -> the three feature maps; remembers what it was given."""

    def __init__(self) -> None:
        super().__init__(
            self._encode,
            "image",
            (1, 3, 1024, 1024),
            output_shapes=[(1, 32, 256, 256), (1, 64, 128, 128), (1, 256, 64, 64)],
        )
        self._outputs = [
            _Meta("high_res_feats_0", (1, 32, 256, 256)),
            _Meta("high_res_feats_1", (1, 64, 128, 128)),
            _Meta("image_embed", (1, 256, 64, 64)),
        ]
        self.images: list[Any] = []

    def _encode(self, feeds: Any) -> list[Any]:
        self.images.append(feeds["image"].copy())
        return [
            np.full((1, 32, 256, 256), 1.0, np.float32),
            np.full((1, 64, 128, 128), 2.0, np.float32),
            np.full((1, 256, 64, 64), 3.0, np.float32),
        ]


class FakeDecoder(FakeSession):
    """Draws, for a box prompt, a rectangle of positive logits at the box's place on the
    256x256 mask grid (which covers the padded 1024x1024 input); else a disc around the first
    point. `ious` ranks the three masks; the other two are empty (negative). `scale` grows or
    shrinks that rectangle about its centre (clipped to the grid)."""

    NAMES = (
        "image_embed",
        "high_res_feats_0",
        "high_res_feats_1",
        "point_coords",
        "point_labels",
        "mask_input",
        "has_mask_input",
    )

    def __init__(
        self,
        ious: tuple[float, float, float] = (0.2, 0.9, 0.4),
        empty: bool = False,
        scale: float = 1.0,
    ) -> None:
        super().__init__(
            self._decode, "image_embed", (1, 256, 64, 64), output_shapes=[(1, 3, 256, 256), (1, 3)]
        )
        self.ious = ious
        self.empty = empty
        self.scale = scale
        self._inputs = [_Meta(name, ()) for name in self.NAMES]
        self._inputs[0].shape = [1, 256, 64, 64]

    def _decode(self, feeds: Any) -> list[Any]:
        assert set(feeds) == set(self.NAMES), sorted(feeds)
        coords = feeds["point_coords"][0]
        labels = feeds["point_labels"][0]
        masks = np.full((1, 3, 256, 256), -10.0, dtype=np.float32)
        if not self.empty:
            best = int(np.argmax(self.ious))
            if 2.0 in labels:
                x0, y0 = coords[list(labels).index(2.0)] / 4.0
                x1, y1 = coords[list(labels).index(3.0)] / 4.0
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                hx, hy = (x1 - x0) / 2 * self.scale, (y1 - y0) / 2 * self.scale
                rows = slice(max(round(cy - hy), 0), round(cy + hy))
                cols = slice(max(round(cx - hx), 0), round(cx + hx))
                masks[0, best, rows, cols] = 10.0
            else:
                cx, cy = coords[0] / 4.0
                yy, xx = np.mgrid[0:256, 0:256]
                masks[0, best][(yy - cy) ** 2 + (xx - cx) ** 2 < 100] = 10.0
        return [masks, np.array([self.ious], dtype=np.float32)]

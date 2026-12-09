"""SAM 2.1 wrapper: preprocessing, prompts, mask mapping (fake encoder and decoder)."""

from typing import Any

import numpy as np
import pytest

from nightlab.tools.sam import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIDE,
    SamSegmenter,
    sam_from_models,
)
from tests.onnx_fakes import install_sessions
from tests.sam_fakes import FakeDecoder, FakeEncoder


def image(height: int, width: int, value: int = 128) -> Any:
    return np.full((height, width, 3), value, dtype=np.uint8)


def test_constants_follow_the_contract() -> None:
    assert INPUT_SIDE == 1024
    assert IMAGENET_MEAN == (123.675, 116.28, 103.53)
    assert IMAGENET_STD == (58.395, 57.12, 57.375)


def test_the_image_is_resized_normalised_and_padded_at_the_bottom_right() -> None:
    encoder = FakeEncoder()
    sam = SamSegmenter(encoder, FakeDecoder())
    sam.encode(image(300, 600, 200))  # long side 600 -> scale 1024/600
    tensor = encoder.images[0]
    assert tensor.shape == (1, 3, 1024, 1024) and tensor.dtype == np.float32
    expected = [(200 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD, strict=True)]
    assert tensor[0, :, 100, 100] == pytest.approx(expected, abs=1e-4)
    assert tensor[0, :, 511, 1023] == pytest.approx(expected, abs=1e-4)  # last real row
    assert (tensor[0, :, 513:, :] == 0).all()  # padding below (zeros after normalisation)


def test_input_channels_are_rgb() -> None:
    encoder = FakeEncoder()
    sam = SamSegmenter(encoder, FakeDecoder())
    colour = np.zeros((20, 40, 3), dtype=np.uint8)
    colour[..., 0] = 10  # the caller passes RGB
    colour[..., 2] = 250
    sam.encode(colour)
    tensor = encoder.images[0][0]
    assert tensor[0, 5, 5] < tensor[2, 5, 5]  # R is low, B high: (10-m)/s < (250-m)/s


def test_encoding_is_cached_per_image() -> None:
    encoder = FakeEncoder()
    sam = SamSegmenter(encoder, FakeDecoder())
    sam.encode(image(100, 200))
    sam.box_mask((10, 10, 50, 50))
    sam.box_mask((20, 20, 60, 60))
    assert len(encoder.images) == 1
    sam.encode(image(100, 200))  # a new image is encoded again
    assert len(encoder.images) == 2


@pytest.mark.parametrize("shape", [(200, 300), (400, 150), (256, 256), (101, 303)])
def test_a_box_prompt_gives_a_mask_at_the_boxes_place(shape: tuple[int, int]) -> None:
    height, width = shape
    sam = SamSegmenter(FakeEncoder(), FakeDecoder())
    sam.encode(image(height, width))
    box = (width * 0.25, height * 0.3, width * 0.7, height * 0.8)
    mask = sam.box_mask(box)
    assert mask.shape == (height, width) and mask.dtype == np.float32
    assert mask.min() >= 0.0 and mask.max() <= 1.0
    inside = mask > 0.5
    ys, xs = np.nonzero(inside)
    tolerance = 1024 / max(height, width) * 0 + max(height, width) / 256 * 2 + 2
    assert abs(xs.min() - box[0]) <= tolerance and abs(xs.max() - box[2]) <= tolerance
    assert abs(ys.min() - box[1]) <= tolerance and abs(ys.max() - box[3]) <= tolerance
    assert mask[int(height * 0.55), int(width * 0.45)] > 0.99
    assert mask[2, 2] < 0.01


def test_prompts_are_built_as_the_model_expects() -> None:
    decoder = FakeDecoder()
    sam = SamSegmenter(FakeEncoder(), decoder)
    sam.encode(image(500, 1000))  # scale 1.024
    sam.box_mask((100, 50, 400, 300))
    feeds = decoder.calls[0]
    scale = 1024 / 1000
    assert feeds["point_coords"].shape == (1, 3, 2)
    expected = [[100 * scale, 50 * scale], [400 * scale, 300 * scale], [0.0, 0.0]]
    assert np.allclose(feeds["point_coords"][0], expected, atol=1e-3)
    assert feeds["point_labels"].tolist() == [[2.0, 3.0, -1.0]]
    assert feeds["mask_input"].shape == (1, 1, 256, 256) and not feeds["mask_input"].any()
    assert feeds["has_mask_input"].tolist() == [0.0]
    assert feeds["image_embed"].shape == (1, 256, 64, 64)
    assert feeds["high_res_feats_0"].shape == (1, 32, 256, 256)
    assert feeds["high_res_feats_1"].shape == (1, 64, 128, 128)
    assert feeds["point_coords"].dtype == np.float32


def test_point_prompts_with_foreground_and_background_labels() -> None:
    decoder = FakeDecoder()
    sam = SamSegmenter(FakeEncoder(), decoder)
    sam.encode(image(256, 256))
    mask = sam.point_mask([(128, 128)], [(10, 10)])
    feeds = decoder.calls[0]
    assert feeds["point_labels"].tolist() == [[1.0, 0.0, -1.0]]
    assert mask[128, 128] > 0.99  # the fake draws a disc around the first point


def test_the_most_confident_of_the_three_masks_wins() -> None:
    sam = SamSegmenter(FakeEncoder(), FakeDecoder(ious=(0.1, 0.2, 0.95)))
    sam.encode(image(256, 256))
    assert sam.box_mask((64, 64, 192, 192))[128, 128] > 0.99
    sam = SamSegmenter(FakeEncoder(), FakeDecoder(ious=(0.1, 0.2, 0.95), empty=True))
    sam.encode(image(256, 256))
    assert sam.box_mask((64, 64, 192, 192)).max() < 0.01


def test_prompting_before_encoding_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="encode"):
        SamSegmenter(FakeEncoder(), FakeDecoder()).box_mask((0, 0, 10, 10))


def test_boxes_are_clamped_to_the_image() -> None:
    decoder = FakeDecoder()
    sam = SamSegmenter(FakeEncoder(), decoder)
    sam.encode(image(100, 200))
    sam.box_mask((-50, -20, 500, 400))
    coords = decoder.calls[0]["point_coords"][0]
    scale = 1024 / 200
    assert np.allclose(coords[0], [0.0, 0.0])
    assert np.allclose(coords[1], [200 * scale, 100 * scale], atol=1e-3)


def test_sam_from_models_uses_the_catalogue_members(monkeypatch: pytest.MonkeyPatch) -> None:
    encoder, decoder = FakeEncoder(), FakeDecoder()
    install_sessions(
        monkeypatch, {"sam21-small/encoder.onnx": encoder, "sam21-small/decoder.onnx": decoder}
    )
    sam = sam_from_models()
    sam.encode(image(64, 64))
    assert len(encoder.images) == 1

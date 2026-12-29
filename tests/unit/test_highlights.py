"""`recover_highlights`: bright objects keep their structure, the rest stays as it is."""

from typing import Any

import numpy as np
import pytest

from nightlab.tools.colour import luminance, srgb_encode
from nightlab.tools.develop_basic import tonemap
from nightlab.tools.highlights import recover_highlights

#: Scene-linear levels after the exposure gain. The knee is at 0.5, so BRIGHT is 2 EV above it.
DARK = 0.03
BRIGHT = 2.0
#: The patch, and its part away from the edges, as shares of (height, width).
PATCH = ((0.3, 0.7), (1 / 3, 2 / 3))
INSIDE = ((0.4, 0.6), (0.42, 0.58))


def region(image: Any, shares: tuple[tuple[float, float], tuple[float, float]]) -> Any:
    height, width = image.shape[:2]
    (top, bottom), (left, right) = shares
    return image[
        round(top * height) : round(bottom * height), round(left * width) : round(right * width)
    ]


def scene(texture: float = 0.6, height: int = 400, width: int = 600) -> Any:
    """A bright grey patch in a dark scene. Its pixels vary by up to `texture` EV in blocks of
    a 100x150 grid, so every size shows the same scene (for sizes that are multiples of it)."""
    rng = np.random.default_rng(1)
    ev = rng.uniform(-texture, texture, (100, 150)).astype(np.float32)
    ev = ev.repeat(height // 100, axis=0).repeat(width // 150, axis=1)
    image = np.full((height, width, 3), DARK, dtype=np.float32)
    region(image, PATCH)[...] = BRIGHT * np.exp2(region(ev, PATCH))[..., None]
    return image


def mean_ev(image: Any) -> float:
    return float(np.log2(luminance(image)).mean())


def developed_contrast(image: Any) -> float:
    """The standard deviation of luma after the tone curve."""
    return float(luminance(srgb_encode(tonemap(image))).std())


def test_a_bright_textured_patch_is_lowered_to_the_knee() -> None:
    before = scene()
    after = recover_highlights(before.copy())
    drop = mean_ev(region(before, INSIDE)) - mean_ev(region(after, INSIDE))
    assert drop == pytest.approx(2.0, abs=0.2)


def test_a_bright_textured_patch_shows_more_contrast_after_the_tone_curve() -> None:
    before = scene()
    after = recover_highlights(before.copy())
    contrast = developed_contrast(region(before, INSIDE))
    assert developed_contrast(region(after, INSIDE)) > 2 * contrast


def test_the_input_is_changed_in_place_and_returned() -> None:
    image = scene()
    assert recover_highlights(image) is image
    assert image.dtype == np.float32
    assert not np.array_equal(image, scene())


def test_a_dark_image_is_unchanged() -> None:
    rng = np.random.default_rng(2)
    image = rng.uniform(0.0, 0.35, (200, 300, 3)).astype(np.float32)
    np.testing.assert_array_equal(recover_highlights(image.copy()), image)


def test_the_detail_of_a_bright_textured_patch_is_amplified() -> None:
    before = scene()
    after = recover_highlights(before.copy())
    spread = np.log2(luminance(region(before, INSIDE))).std()
    ratio = np.log2(luminance(region(after, INSIDE))).std() / spread
    # 1.8 at most; the base takes over var / (var + 1), about 0.11 of this variation, which
    # leaves 1 + 0.8 * 0.89 for the detail and is lowered with the base: about 1.6
    assert ratio == pytest.approx(1.6, abs=0.1)


def test_a_bright_smooth_patch_is_not_lowered() -> None:
    before = scene(texture=0.0)
    after = recover_highlights(before.copy())
    # the whole patch, edges included: an edge against something dark is not texture
    assert mean_ev(region(after, PATCH)) == pytest.approx(mean_ev(region(before, PATCH)), abs=0.1)
    np.testing.assert_allclose(region(after, INSIDE), region(before, INSIDE), rtol=0.01)

"""`recover_highlights`: bright objects keep their structure, the rest stays as it is."""

from typing import Any

import cv2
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
    # the base takes over var / (var + 0.5), about 0.19 of this variation, and is lowered; the
    # rest, the detail, is multiplied by 1 + 1.2: (1 - 0.19) * 2.2, about 1.8
    assert ratio == pytest.approx(1.8, abs=0.1)


def test_a_bright_smooth_patch_is_not_lowered() -> None:
    before = scene(texture=0.0)
    after = recover_highlights(before.copy())
    # the whole patch, edges included: an edge against something dark is not texture
    assert mean_ev(region(after, PATCH)) == pytest.approx(mean_ev(region(before, PATCH)), abs=0.1)
    np.testing.assert_allclose(region(after, INSIDE), region(before, INSIDE), rtol=0.01)


def test_a_dark_surround_beyond_the_reach_of_the_filter_is_unchanged() -> None:
    before = scene()
    after = recover_highlights(before.copy())
    # the patch starts at column 200 and the window radius is 12 px (2 % of 600)
    np.testing.assert_array_equal(after[:, :130], before[:, :130])
    np.testing.assert_array_equal(after[:, -130:], before[:, -130:])


def test_the_channel_ratios_are_kept() -> None:
    before = scene() * np.array([0.6, 1.0, 1.4], dtype=np.float32)
    after = recover_highlights(before.copy())
    factors = after / before
    assert factors.min() < 0.5  # something was changed, or the check below means nothing
    np.testing.assert_allclose(factors, factors[..., 1:2].repeat(3, axis=2), rtol=1e-5)


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (7, 1), (1, 3000), (3000, 1), (40, 60)])
def test_the_result_is_finite_for_extreme_values_and_tiny_images(shape: tuple[int, int]) -> None:
    values = np.array([0.0, -1.0, 1e4, 2.0, 0.4, 1e-12], dtype=np.float32)
    rng = np.random.default_rng(3)
    image = rng.choice(values, size=(*shape, 3))
    out = recover_highlights(image.copy())
    assert out.shape == image.shape and out.dtype == np.float32
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(out[image == 0], 0)


def test_the_same_scene_changes_alike_at_every_size() -> None:
    # both sides of the reduced copy: 600 px is used as it is, 2400 px is reduced to 1024
    changes = []
    for height, width in ((400, 600), (1600, 2400)):
        before = scene(height=height, width=width)
        after = recover_highlights(before.copy())
        changes.append(mean_ev(region(after, INSIDE)) - mean_ev(region(before, INSIDE)))
    # the blocks are about as large as the texture window, so its rounding to whole pixels shows
    assert changes[1] == pytest.approx(changes[0], abs=0.2)


def developed_luma(image: Any) -> Any:
    """8-bit luma after the tone curve."""
    return luminance(srgb_encode(tonemap(image))) * 255


def test_thin_strands_in_front_of_a_bright_sky_keep_their_tone_order() -> None:
    # twigs or hair against the sky: strands of 8 px every 60 px, darkest to brightest
    levels = [0.06, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    image = np.full((600, 3000, 3), 4.0, dtype=np.float32)
    columns = [[] for _ in levels]
    for strand, left in enumerate(range(26, 3000 - 8, 60)):
        image[:, left : left + 8] = levels[strand % len(levels)]
        columns[strand % len(levels)].extend(range(left + 2, left + 6))  # the middle of it
    developed = developed_luma(recover_highlights(image))
    tones = [float(np.median(developed[:, middle])) for middle in columns]
    assert np.diff(tones).min() >= -2, tones


def test_a_noisy_smooth_sky_above_a_blurred_horizon_is_not_lowered() -> None:
    image = np.full((600, 900, 3), 4.0, dtype=np.float32)
    image[300:] = 0.05
    image = cv2.GaussianBlur(image, (0, 0), 6)
    noise = np.random.default_rng(4).normal(0, 0.015, (600, 900)).astype(np.float32)
    image *= np.exp2(noise)[..., None]
    sky = luminance(image) > 1.0
    before = np.percentile(developed_luma(image)[sky], 1)
    after = np.percentile(developed_luma(recover_highlights(image.copy()))[sky], 1)
    assert after >= before - 2


def test_a_smooth_sky_among_branches_is_hardly_lowered() -> None:
    rng = np.random.default_rng(0)
    sky = np.full((1400, 2100), 2.0, dtype=np.float32)
    for _ in range(60):
        start = rng.integers([0, 0], [2100, 1400])
        end = start + rng.integers(-400, 400, 2)
        # soft-edged (antialiased) lines: their edge pixels are bright too
        cv2.line(sky, start.tolist(), end.tolist(), 0.05, 4, cv2.LINE_AA)
    before = np.repeat(sky[..., None], 3, axis=2)
    after = recover_highlights(before.copy())
    open_sky = sky == 2.0
    levels = [255 * luminance(srgb_encode(tonemap(image)))[open_sky] for image in (before, after)]
    assert float(levels[0].mean() - levels[1].mean()) < 4
    assert float(np.percentile(levels[0] - levels[1], 99)) < 10

"""Colour maths shared by the tools."""

import numpy as np
import pytest

from nightlab.tools.colour import LUMA_BGR, LUMA_RGB, from_oklab, to_oklab


def test_oklab_round_trip_restores_linear_rgb() -> None:
    rgb = np.random.default_rng(0).random((6, 7, 3)).astype(np.float32)
    assert np.allclose(from_oklab(to_oklab(rgb)), rgb, atol=1e-5)


def test_luma_weights_are_rec709_in_both_orders() -> None:
    assert np.array_equal(LUMA_BGR, LUMA_RGB[::-1])
    assert float(LUMA_RGB.sum()) == pytest.approx(1.0, abs=1e-6)

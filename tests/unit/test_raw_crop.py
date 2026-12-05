import numpy as np
import pytest

from nightlab.tools.develop_basic import crop_margins_after_flip


@pytest.mark.parametrize(("flip", "k"), [(0, 0), (3, 2), (5, 1), (6, -1)])
def test_default_crop_follows_rotation(flip: int, k: int) -> None:
    height, width = 40, 60
    left, top, crop_w, crop_h = 3, 5, 50, 28
    sensor = np.arange(height * width).reshape(height, width)
    expected = np.rot90(sensor[top : top + crop_h, left : left + crop_w], k)

    rotated = np.rot90(sensor, k)
    ml, mt, mr, mb = crop_margins_after_flip(flip, width, height, left, top, crop_w, crop_h)
    got = rotated[mt : rotated.shape[0] - mb, ml : rotated.shape[1] - mr]
    assert np.array_equal(got, expected)


def test_no_crop_info_gives_zero_margins() -> None:
    assert crop_margins_after_flip(0, 60, 40, 0, 0, 0, 0) == (0, 0, 0, 0)


def test_invalid_crop_ignored() -> None:
    assert crop_margins_after_flip(0, 60, 40, 10, 0, 100, 40) == (0, 0, 0, 0)

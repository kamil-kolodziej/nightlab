"""Overlapping tiles with ramp blending: the geometry shared by the denoisers."""

import numpy as np
import pytest

from nightlab.tools.tiling import blend_tiles, mirror_in_range, mirror_index, tile_spans


def reference_mirror(i: int, n: int) -> int:
    """The periodic mirror reflection (edge sample not repeated), straight from its definition."""
    if n <= 1:
        return 0
    period = 2 * (n - 1)
    i = abs(i) % period
    return period - i if i >= n else i


@pytest.mark.parametrize("n", [1, 2, 3, 8, 11])
def test_mirror_matches_the_periodic_reflection(n: int) -> None:
    indices = np.arange(-40, 60)
    expected = [reference_mirror(int(i), n) for i in indices]
    assert mirror_index(indices, n).tolist() == expected


def test_mirror_in_range_works_inside_a_sub_range() -> None:
    indices = np.arange(-3, 14)
    result = mirror_in_range(indices, 2, 10)
    assert result.min() == 2 and result.max() == 9
    assert result[indices == 2][0] == 2 and result[indices == 1][0] == 3
    assert result[indices == 10][0] == 8  # reflected about the last sample, not repeated


def test_mirror_keeps_the_parity_of_even_length_ranges() -> None:
    indices = np.arange(-30, 50)
    mirrored = mirror_in_range(indices, 0, 10)  # an even span
    assert ((mirrored % 2) == (indices % 2)).all()


def test_spans_cover_the_extent_with_cores() -> None:
    spans = tile_spans(1000, step=448)
    assert [(s.start, s.end) for s in spans] == [(0, 448), (448, 896), (896, 1000)]
    assert spans[0].has_prev is False and spans[0].has_next is True
    assert spans[-1].has_next is False and spans[1].has_prev is True
    assert tile_spans(100, step=448)[0].has_next is False
    assert tile_spans(0, step=10) == []


@pytest.mark.parametrize(
    "height, width, tile, overlap, scale",
    [(100, 90, 32, 4, 1), (37, 71, 32, 4, 2), (5, 200, 32, 8, 1), (130, 130, 64, 16, 2)],
)
def test_weights_sum_to_one_everywhere(
    height: int, width: int, tile: int, overlap: int, scale: int
) -> None:
    """Blending tiles that are all ones must give ones: the ramps add up to 1 at every seam."""

    def produce(y0: int, x0: int) -> np.ndarray:  # type: ignore[type-arg]
        return np.ones((2, tile * scale, tile * scale), dtype=np.float32)

    result = blend_tiles((2, height * scale, width * scale), tile, overlap, scale, produce)
    assert result.shape == (2, height * scale, width * scale)
    assert np.abs(result - 1.0).max() < 1e-5


@pytest.mark.parametrize("scale", [1, 2])
def test_a_gradient_round_trips_without_seams(scale: int) -> None:
    height, width, tile, overlap = 90, 110, 32, 6
    yy, xx = np.mgrid[0 : height * scale, 0 : width * scale].astype(np.float32)
    truth = np.stack([yy * 0.01 + xx * 0.002, xx * 0.01 - yy * 0.003])

    def produce(y0: int, x0: int) -> np.ndarray:  # type: ignore[type-arg]
        # the tile covers the core plus `overlap` on every side (mirror-padded outside)
        rows = np.arange((y0 - overlap) * scale, (y0 - overlap + tile) * scale)
        cols = np.arange((x0 - overlap) * scale, (x0 - overlap + tile) * scale)
        r = mirror_index(rows, height * scale)
        c = mirror_index(cols, width * scale)
        return truth[:, r][:, :, c]

    result = blend_tiles((2, height * scale, width * scale), tile, overlap, scale, produce)
    # inside the image the tiles agree with the truth, so the blend equals it
    assert np.abs(result - truth).max() < 1e-4


def test_different_tiles_fade_into_each_other_over_the_seam() -> None:
    tile, overlap = 64, 8

    def produce(y0: int, x0: int) -> np.ndarray:  # type: ignore[type-arg]
        return np.full((1, tile, tile), float(x0 // (tile - 2 * overlap) + 1), dtype=np.float32)

    result = blend_tiles((1, 20, 3 * (tile - 2 * overlap)), tile, overlap, 1, produce)
    row = result[0, 5]
    assert row[0] == pytest.approx(1.0)  # far from any seam: the first tile alone
    seam = tile - 2 * overlap  # the boundary of the first and second core
    assert row[seam - overlap - 1] == pytest.approx(1.0)
    assert row[seam + overlap] == pytest.approx(2.0)
    ramp = row[seam - overlap : seam + overlap]
    assert (np.diff(ramp) > 0).all() and ramp[0] > 1.0 and ramp[-1] < 2.0


def test_tile_must_leave_room_for_the_ramps() -> None:
    with pytest.raises(ValueError, match="tile"):
        blend_tiles((1, 10, 10), 16, 8, 1, lambda y, x: np.zeros((1, 16, 16), np.float32))

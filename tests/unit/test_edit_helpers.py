"""Shared helpers of the local edits: colour maths, guided filter, reading and writing."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from nightlab.tools.colour import srgb_decode, srgb_encode
from nightlab.tools.editio import load_edit, save_edit, save_unchanged
from nightlab.tools.guided import guided_filter
from nightlab.tools.imageio import read_image, write_jpeg, write_tiff16
from tests.conftest import srgb_profile_bytes


def test_srgb_decode_inverts_encode() -> None:
    values = np.linspace(0, 1, 101, dtype=np.float32)
    assert np.allclose(srgb_encode(srgb_decode(values)), values, atol=1e-5)
    assert srgb_decode(np.array([0.5], dtype=np.float32))[0] == pytest.approx(0.2140, abs=1e-3)


def test_guided_filter_snaps_a_blurred_mask_to_the_image_edge() -> None:
    guide = np.zeros((60, 100), dtype=np.float32)
    guide[:, 50:] = 1.0  # the real edge is at column 50
    mask = cv2.GaussianBlur(guide, (0, 0), 6)  # a soft, misplaced version of it
    mask = np.roll(mask, -3, axis=1)
    refined = guided_filter(guide, mask, radius=8, eps=1e-4)
    assert refined.dtype == np.float32 and refined.shape == mask.shape
    row, original = refined[30], mask[30]
    assert int(np.argmax(np.diff(row))) == 49  # the step now sits at the real edge
    assert np.diff(row)[49] > 0.3 > np.diff(original)[49]
    assert row[60] > 0.85


def test_guided_filter_keeps_flat_masks_flat() -> None:
    guide = np.random.default_rng(0).random((40, 40)).astype(np.float32)
    flat = np.full((40, 40), 0.7, dtype=np.float32)
    assert np.allclose(guided_filter(guide, flat, radius=5, eps=1e-3), 0.7, atol=1e-4)


def test_load_edit_reads_depth_and_profile(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    write_tiff16(path, (np.full((8, 10, 3), 40000, dtype=np.uint16)), srgb_profile_bytes())
    edit = load_edit(path)
    assert edit.image.dtype == np.float32 and edit.image.shape == (8, 10, 3)
    assert edit.image[0, 0, 0] == pytest.approx(40000 / 65535, abs=1e-4)
    assert edit.dtype == np.uint16 and edit.icc == srgb_profile_bytes()


def test_save_edit_keeps_kind_and_depth(tmp_path: Path) -> None:
    tiff = tmp_path / "in.tif"
    write_tiff16(tiff, np.full((8, 10, 3), 20000, dtype=np.uint16))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = save_edit(tiff, out_dir, load_edit(tiff).image * 0.5, load_edit(tiff))
    assert result == out_dir / "in.tif" and read_image(result).dtype == np.uint16
    assert read_image(result)[0, 0, 0] == pytest.approx(10000, abs=2)

    jpeg = tmp_path / "pic.jpg"
    write_jpeg(jpeg, np.full((8, 10, 3), 100, dtype=np.uint8), 95)
    result = save_edit(jpeg, out_dir, load_edit(jpeg).image, load_edit(jpeg))
    assert result == out_dir / "pic.jpg" and read_image(result).dtype == np.uint8


def test_save_unchanged_copies_the_bytes(tmp_path: Path) -> None:
    jpeg = tmp_path / "pic.JPEG"
    write_jpeg(jpeg, np.full((8, 10, 3), 100, dtype=np.uint8), 95)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = save_unchanged(jpeg, out_dir)
    assert result == out_dir / "pic.jpg" and result.read_bytes() == jpeg.read_bytes()

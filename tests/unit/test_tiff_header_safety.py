"""The TIFF header check must see the same dimensions as the decoder does."""

import struct
import subprocess
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from nightlab.tools import imageio
from nightlab.tools.base import PhotoError
from nightlab.tools.imageio import read_image, tiff_dimensions, use_tiff_compression, write_tiff16
from tests.conftest import srgb_profile_bytes

SHORT, LONG = 3, 4


def tiff(entries: list[tuple[int, int, int]]) -> bytes:
    """A classic little-endian TIFF with the given (tag, type, value) entries, in that order.
    There is no image data: only the header is meant to be read."""
    ifd = struct.pack("<H", len(entries))
    for tag, kind, value in entries:
        packed = struct.pack("<H", value) + b"\0\0" if kind == SHORT else struct.pack("<I", value)
        ifd += struct.pack("<HHI", tag, kind, 1) + packed
    return b"II*\0" + struct.pack("<I", 8) + ifd + struct.pack("<I", 0)


def write(tmp_path: Path, entries: list[tuple[int, int, int]]) -> Path:
    path = tmp_path / "A.tif"
    path.write_bytes(tiff(entries))
    return path


BASE = [(256, LONG, 100), (257, LONG, 50), (258, SHORT, 16), (277, SHORT, 3)]


def test_a_plain_header_is_read(tmp_path: Path) -> None:
    assert tiff_dimensions(write(tmp_path, BASE)) == (100, 50)


@pytest.mark.parametrize(
    "entries",
    [
        [(256, LONG, 10), (256, LONG, 30000), (257, LONG, 50)],  # last wins here, first in libtiff
        [(256, LONG, 30000), (256, LONG, 10), (257, LONG, 50)],
        [(256, LONG, 100), (257, LONG, 50), (257, LONG, 40000), (258, SHORT, 16)],
        [(256, LONG, 100), (257, LONG, 50), (258, SHORT, 16), (258, SHORT, 8)],  # any tag twice
    ],
)
def test_duplicate_tags_are_refused_before_any_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entries: list[tuple[int, int, int]]
) -> None:
    monkeypatch.setattr("cv2.imdecode", lambda *a, **k: pytest.fail("decoded"))
    with pytest.raises(PhotoError, match=r"duplicate|order"):
        read_image(write(tmp_path, entries))


def test_tags_out_of_order_are_refused(tmp_path: Path) -> None:
    entries = [(257, LONG, 50), (256, LONG, 100), (258, SHORT, 16)]
    with pytest.raises(PhotoError, match="order"):
        tiff_dimensions(write(tmp_path, entries))


@pytest.mark.parametrize("samples", [1, 3, 4])
def test_one_three_or_four_samples_per_pixel_are_fine(tmp_path: Path, samples: int) -> None:
    entries = [*BASE[:3], (277, SHORT, samples)]
    assert tiff_dimensions(write(tmp_path, entries)) == (100, 50)


@pytest.mark.parametrize("samples", [0, 2, 5, 65535])
def test_other_sample_counts_are_refused(tmp_path: Path, samples: int) -> None:
    entries = [*BASE[:3], (277, SHORT, samples)]
    with pytest.raises(PhotoError, match="samples per pixel"):
        tiff_dimensions(write(tmp_path, entries))


def test_a_missing_sample_count_means_one(tmp_path: Path) -> None:
    assert tiff_dimensions(write(tmp_path, BASE[:3])) == (100, 50)


def test_dimensions_that_pillow_reads_differently_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Opened:
        size = (7, 7)

        def __enter__(self) -> "Opened":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(imageio.Image, "open", lambda path: Opened())
    with pytest.raises(PhotoError, match="disagree"):
        tiff_dimensions(write(tmp_path, BASE))


def test_a_header_that_pillow_cannot_open_is_not_a_problem(tmp_path: Path) -> None:
    assert tiff_dimensions(write(tmp_path, BASE)) == (100, 50)  # no image data: Pillow fails


@pytest.mark.parametrize("mode", ["deflate", "lzw", "none"])
def test_real_tiffs_still_load(tmp_path: Path, mode: str) -> None:
    image = (np.arange(30 * 40 * 3).reshape(30, 40, 3) * 7 % 65535).astype(np.uint16)
    path = tmp_path / "A.tif"
    with use_tiff_compression(mode):
        write_tiff16(path, image, b"")
    assert tiff_dimensions(path) == (40, 30)
    assert np.array_equal(read_image(path), image)


def test_an_eight_bit_tiff_and_a_grey_one_still_load(tmp_path: Path) -> None:
    import cv2

    for name, array in (
        ("rgb", np.full((20, 30, 3), 90, np.uint8)),
        ("grey", np.full((20, 30), 90, np.uint8)),
    ):
        path = tmp_path / f"{name}.tif"
        cv2.imwrite(str(path), array)
        assert read_image(path).shape[:2] == (20, 30)


@pytest.mark.parametrize("dtype, white", [(np.uint8, 255), (np.uint16, 65535)])
def test_transparent_rgba_tiff_is_composited_on_white(
    tmp_path: Path, dtype: type, white: int
) -> None:
    import cv2

    rgba = np.zeros((10, 12, 4), dtype)  # BGRA: black everywhere, fully transparent
    rgba[:5, :, 3] = white  # the top half is opaque black
    rgba[5:, 6:, :3] = white // 2  # bottom right: grey, still transparent
    path = tmp_path / "A.tif"
    assert cv2.imwrite(str(path), rgba)
    image = read_image(path)
    assert image.shape == (10, 12, 3) and image.dtype == dtype
    assert (image[:5] == 0).all()  # opaque pixels keep their colour
    assert (image[5:] == white).all()  # transparent pixels become white


def _pillow_rgba_tiff(path: Path) -> None:
    from PIL import Image

    rgba = np.zeros((4, 4, 4), np.uint8)
    rgba[..., :] = (255, 64, 128, 128)  # RGB, half transparent (Pillow writes ExtraSamples=2)
    Image.fromarray(rgba, "RGBA").save(path)


def test_opencv_decodes_unassociated_eight_bit_alpha_premultiplied(tmp_path: Path) -> None:
    """Pins the decoder behaviour `read_image` relies on: if OpenCV or libtiff stop
    premultiplying 8-bit ExtraSamples=2 TIFFs, the compositing must change with them."""
    import cv2

    path = tmp_path / "A.tif"
    _pillow_rgba_tiff(path)
    decoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert np.abs(decoded[0, 0].astype(int) - [64, 32, 128, 128]).max() <= 1  # BGRA


def test_eight_bit_rgba_tiff_from_pillow_is_composited_on_white_once(tmp_path: Path) -> None:
    path = tmp_path / "A.tif"
    _pillow_rgba_tiff(path)
    image = read_image(path)
    # 50 % of (128, 64, 255) over white: B 191, G 159, R 255 (computed by hand, BGR order)
    assert np.abs(image[0, 0].astype(int) - [191, 159, 255]).max() <= 1


def _with_extra_samples(data: bytes, value: int, items: int = 1) -> bytes:
    """Add an ExtraSamples tag (338) to the first IFD of a little-endian TIFF without one."""
    (ifd,) = struct.unpack_from("<I", data, 4)
    (count,) = struct.unpack_from("<H", data, ifd)
    entries = [data[ifd + 2 + 12 * i : ifd + 14 + 12 * i] for i in range(count)]
    entries.append(struct.pack("<HHII", 338, 3, items, value))
    entries.sort(key=lambda entry: struct.unpack_from("<H", entry)[0])
    out = bytearray(data)
    if len(out) % 2:
        out.append(0)
    new_ifd = len(out)
    out += struct.pack("<H", len(entries)) + b"".join(entries) + data[ifd + 2 + 12 * count :][:4]
    struct.pack_into("<I", out, 4, new_ifd)
    return bytes(out)


@pytest.mark.parametrize(
    "extra, expected",
    [
        (
            None,
            [
                16000 * 32768 // 65535 + 32767,
                8000 * 32768 // 65535 + 32767,
                32000 * 32768 // 65535 + 32767,
            ],
        ),
        (
            2,
            [
                16000 * 32768 // 65535 + 32767,
                8000 * 32768 // 65535 + 32767,
                32000 * 32768 // 65535 + 32767,
            ],
        ),
        (1, [16000 + 32767, 8000 + 32767, 32000 + 32767]),
    ],
    ids=["no tag: straight", "unassociated: straight", "associated: premultiplied"],
)
def test_sixteen_bit_rgba_tiff_alpha_kind_decides_the_compositing(
    tmp_path: Path, extra: int | None, expected: list[int]
) -> None:
    import cv2

    bgra = np.zeros((4, 4, 4), np.uint16)
    bgra[..., :] = (16000, 8000, 32000, 32768)  # about half transparent
    ok, buf = cv2.imencode(".tif", bgra)
    assert ok
    data = buf.tobytes() if extra is None else _with_extra_samples(buf.tobytes(), extra)
    path = tmp_path / "A.tif"
    path.write_bytes(data)
    assert np.abs(read_image(path)[0, 0].astype(int) - expected).max() <= 2


def test_invalid_associated_alpha_does_not_wrap_around(tmp_path: Path) -> None:
    import cv2

    bgra = np.zeros((4, 4, 4), np.uint16)
    bgra[..., :3] = 65535  # colour at maximum with alpha 0: impossible for premultiplied data
    ok, buf = cv2.imencode(".tif", bgra)
    assert ok
    path = tmp_path / "A.tif"
    path.write_bytes(_with_extra_samples(buf.tobytes(), 1))
    assert (read_image(path) == 65535).all()


def test_an_extra_samples_list_outside_the_tag_is_treated_as_straight_alpha(
    tmp_path: Path,
) -> None:
    entries = [(256, LONG, 100), (257, LONG, 50), (277, SHORT, 4)]
    data = bytearray(tiff(entries))
    # tag 338 with three values stored elsewhere: the field holds an offset whose low bytes
    # read as 1, which must not be taken for "associated alpha"
    ifd_end = 8 + 2 + 12 * len(entries)
    data[8:10] = struct.pack("<H", len(entries) + 1)
    data[ifd_end:ifd_end] = struct.pack("<HHII", 338, SHORT, 3, 0x10001)
    path = tmp_path / "A.tif"
    path.write_bytes(bytes(data))
    assert imageio._tiff_header(path) == (100, 50, 0)


def test_the_decoder_pixel_cap_is_set_before_opencv_is_imported() -> None:
    code = (
        "import nightlab.tools.imageio as m, os, sys\n"
        "print(os.environ['OPENCV_IO_MAX_IMAGE_PIXELS'], m.MAX_PIXELS, 'cv2' in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    cap, limit, _ = out.stdout.split()
    assert cap == limit == "120000000", out.stderr
    first = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import nightlab, os; print('cv2' in __import__('sys').modules,"
            " os.environ['OPENCV_IO_MAX_IMAGE_PIXELS'])",
        ],
        capture_output=True,
        text=True,
    )
    assert first.stdout.split() == ["False", "120000000"], first.stderr


def icc_entry(data: bytes) -> int:
    """Byte position of the ICC profile entry in the first IFD of a little-endian TIFF."""
    (ifd,) = struct.unpack_from("<I", data, 4)
    (count,) = struct.unpack_from("<H", data, ifd)
    for index in range(count):
        position = ifd + 2 + 12 * index
        if struct.unpack_from("<H", data, position)[0] == imageio.ICC_TAG:
            return position
    raise AssertionError("no ICC profile entry")


@pytest.mark.parametrize(
    "field, value",
    [(4, 0xFFFFFF00), (8, 0xFFFFFF00)],
    ids=["length past the end", "offset past the end"],
)
def test_a_corrupt_icc_tag_is_ignored(tmp_path: Path, field: int, value: int) -> None:
    path = tmp_path / "A.tif"
    write_tiff16(path, np.zeros((8, 8, 3), np.uint16), srgb_profile_bytes())
    data = bytearray(path.read_bytes())
    assert data[:2] == b"II"
    struct.pack_into("<I", data, icc_entry(data) + field, value)  # count or offset of the tag
    path.write_bytes(bytes(data))
    tracemalloc.start()
    try:
        profile = imageio.read_icc_profile(path)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert profile is None
    assert peak < 1_000_000  # nothing near the claimed length is allocated


def test_an_icc_tag_without_the_acsp_signature_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "A.tif"
    write_tiff16(path, np.zeros((8, 8, 3), np.uint16), b"ICC" + bytes(200))
    assert imageio.read_icc_profile(path) is None
    write_tiff16(path, np.zeros((8, 8, 3), np.uint16), srgb_profile_bytes())
    assert imageio.read_icc_profile(path) == srgb_profile_bytes()

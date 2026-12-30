"""Loading a small, upright BGR preview of a photo for judges."""

import io
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import rawpy
from PIL import ExifTags, Image

from nightlab.plugin import JudgeInput, PhotoError, load_preview
from nightlab.preview import load_camera_view
from tests.conftest import make_tiff16


def save_jpeg(
    path: Path, color: tuple[int, int, int], size: tuple[int, int] = (64, 48), orientation: int = 1
) -> Path:
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = orientation
    Image.new("RGB", size, color).save(path, format="JPEG", quality=95, exif=exif)
    return path


def photo(working: Path, sources: list[Path] | None = None) -> JudgeInput:
    kinds = {".arw": "raw", ".tif": "tiff", ".jpg": "jpeg"}
    return JudgeInput(
        stem=working.stem,
        working_file=working,
        kind=kinds[working.suffix.lower()],
        source_files=sources or [],
        scores={},
    )


class Near:
    """Compares equal to a colour within a small JPEG rounding tolerance."""

    def __init__(self, *expected: int) -> None:
        self.expected = expected

    def __eq__(self, other: object) -> bool:
        return isinstance(other, tuple) and all(
            abs(a - b) <= 2 for a, b in zip(other, self.expected, strict=True)
        )

    def __repr__(self) -> str:
        return f"Near{self.expected}"


def mean_bgr(image: Any) -> tuple[int, ...]:
    return tuple(round(float(v)) for v in image.reshape(-1, 3).mean(axis=0))


class FakeRaw:
    def __init__(self, thumb: Any = None, error: Exception | None = None) -> None:
        self.thumb = thumb
        self.error = error
        self.postprocess_kwargs: dict[str, Any] | None = None
        self.opened: str | None = None

    def __enter__(self) -> "FakeRaw":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def extract_thumb(self) -> Any:
        if self.error is not None:
            raise self.error
        return self.thumb

    def postprocess(self, **kwargs: Any) -> Any:
        self.postprocess_kwargs = kwargs
        img = np.zeros((1000, 1600, 3), dtype=np.uint8)
        img[:, :] = (10, 200, 30)  # RGB
        return img


@pytest.fixture
def fake_raw(monkeypatch: pytest.MonkeyPatch) -> Any:
    def install(raw: FakeRaw) -> FakeRaw:
        def imread(path: str) -> FakeRaw:
            raw.opened = str(path)
            return raw

        monkeypatch.setattr(rawpy, "imread", imread)
        return raw

    return install


def jpeg_bytes(color: tuple[int, int, int], size: tuple[int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def test_camera_jpeg_is_preferred_over_the_working_file(tmp_path: Path) -> None:
    camera = save_jpeg(tmp_path / "A.JPG", (255, 0, 0))  # red
    working = make_tiff16(tmp_path / "A.tif")
    result = load_preview(photo(working, [tmp_path / "A.ARW", camera]))
    assert result.dtype == np.uint8 and result.shape == (48, 64, 3)
    assert mean_bgr(result) == Near(0, 0, 255)  # BGR order


def test_working_jpeg_is_used_without_camera_jpeg(tmp_path: Path) -> None:
    working = save_jpeg(tmp_path / "A.jpg", (0, 255, 0))
    assert mean_bgr(load_preview(photo(working))) == Near(0, 255, 0)


def test_working_tiff_is_used_and_converted_to_8_bit(tmp_path: Path) -> None:
    working = make_tiff16(tmp_path / "A.tif", height=30, width=40)
    result = load_preview(photo(working))
    assert result.dtype == np.uint8 and result.shape == (30, 40, 3)
    assert result.max() > 100


def test_raw_uses_the_embedded_thumbnail(tmp_path: Path, fake_raw: Any) -> None:
    thumb = SimpleNamespace(
        format=rawpy.ThumbFormat.JPEG, data=jpeg_bytes((0, 0, 255), (1800, 1200))
    )
    raw = fake_raw(FakeRaw(thumb))
    working = tmp_path / "A.ARW"
    working.write_bytes(b"raw")
    result = load_preview(photo(working))
    assert raw.opened == str(working) and raw.postprocess_kwargs is None
    assert result.shape == (1000, 1500, 3) and mean_bgr(result) == Near(255, 0, 0)


def test_raw_bitmap_thumbnail(tmp_path: Path, fake_raw: Any) -> None:
    bitmap = np.zeros((1000, 1600, 3), dtype=np.uint8)
    bitmap[:, :] = (200, 100, 50)  # RGB
    fake_raw(FakeRaw(SimpleNamespace(format=rawpy.ThumbFormat.BITMAP, data=bitmap)))
    working = tmp_path / "A.ARW"
    working.write_bytes(b"raw")
    assert mean_bgr(load_preview(photo(working))) == Near(50, 100, 200)


def test_grayscale_bitmap_thumbnail_gives_a_bgr_preview(tmp_path: Path, fake_raw: Any) -> None:
    bitmap = np.full((1000, 1600, 1), 100, dtype=np.uint8)  # rawpy keeps the channel axis
    fake_raw(FakeRaw(SimpleNamespace(format=rawpy.ThumbFormat.BITMAP, data=bitmap)))
    working = tmp_path / "A.ARW"
    working.write_bytes(b"raw")
    preview = load_preview(photo(working))
    assert preview.shape == (938, 1500, 3) and preview.dtype == np.uint8
    assert mean_bgr(preview) == Near(100, 100, 100)


def test_raw_without_thumbnail_falls_back_to_half_size_decode(
    tmp_path: Path, fake_raw: Any
) -> None:
    raw = fake_raw(FakeRaw(error=rawpy.LibRawNoThumbnailError("none")))
    working = tmp_path / "A.ARW"
    working.write_bytes(b"raw")
    result = load_preview(photo(working))
    assert raw.postprocess_kwargs is not None and raw.postprocess_kwargs["half_size"] is True
    assert raw.postprocess_kwargs["output_bps"] == 8
    assert result.shape == (938, 1500, 3) and mean_bgr(result) == (30, 200, 10)


def test_tiny_embedded_thumbnail_is_not_good_enough(tmp_path: Path, fake_raw: Any) -> None:
    thumb = SimpleNamespace(format=rawpy.ThumbFormat.JPEG, data=jpeg_bytes((9, 9, 9), (160, 120)))
    raw = fake_raw(FakeRaw(thumb))
    working = tmp_path / "A.ARW"
    working.write_bytes(b"raw")
    result = load_preview(photo(working))
    assert raw.postprocess_kwargs is not None and result.shape == (938, 1500, 3)


def test_exif_orientation_is_applied(tmp_path: Path) -> None:
    working = save_jpeg(tmp_path / "A.jpg", (10, 20, 30), size=(64, 48), orientation=6)
    assert load_preview(photo(working)).shape == (64, 48, 3)  # rotated to portrait


def test_orientation_of_a_raw_thumbnail_is_applied(tmp_path: Path, fake_raw: Any) -> None:
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 8
    buffer = io.BytesIO()
    Image.new("RGB", (1800, 1350), (1, 2, 3)).save(buffer, format="JPEG", exif=exif)
    fake_raw(FakeRaw(SimpleNamespace(format=rawpy.ThumbFormat.JPEG, data=buffer.getvalue())))
    working = tmp_path / "A.ARW"
    working.write_bytes(b"raw")
    assert load_preview(photo(working)).shape == (1500, 1125, 3)


def test_long_side_is_limited_to_max_side(tmp_path: Path) -> None:
    working = save_jpeg(tmp_path / "A.jpg", (50, 60, 70), size=(3000, 2000))
    assert load_preview(photo(working)).shape == (1000, 1500, 3)
    assert load_preview(photo(working), max_side=300).shape == (200, 300, 3)
    portrait = save_jpeg(tmp_path / "B.jpg", (50, 60, 70), size=(2000, 3000))
    assert load_preview(photo(portrait)).shape == (1500, 1000, 3)


def test_small_images_are_not_enlarged(tmp_path: Path) -> None:
    working = save_jpeg(tmp_path / "A.jpg", (50, 60, 70), size=(64, 48))
    assert load_preview(photo(working)).shape == (48, 64, 3)


def test_unreadable_camera_jpeg_falls_back_to_the_working_file(tmp_path: Path) -> None:
    camera = tmp_path / "A.JPG"
    camera.write_bytes(b"not a jpeg")
    working = make_tiff16(tmp_path / "A.tif", height=30, width=40)
    assert load_preview(photo(working, [camera])).shape == (30, 40, 3)


def test_nothing_readable_raises_photo_error(tmp_path: Path) -> None:
    working = tmp_path / "A.jpg"
    working.write_bytes(b"garbage")
    with pytest.raises(PhotoError, match="preview"):
        load_preview(photo(working))


def test_source_smaller_than_max_side_is_skipped_for_the_next_one(
    tmp_path: Path, fake_raw: Any
) -> None:
    thumb = SimpleNamespace(
        format=rawpy.ThumbFormat.JPEG, data=jpeg_bytes((0, 0, 255), (1000, 700))
    )
    raw = fake_raw(FakeRaw(thumb))
    working = tmp_path / "A.ARW"
    working.write_bytes(b"raw")
    result = load_preview(photo(working))  # max_side 1500: a 1000 px thumbnail is too small
    assert raw.postprocess_kwargs is not None and result.shape == (938, 1500, 3)
    raw.postprocess_kwargs = None
    assert load_preview(photo(working), max_side=900).shape == (630, 900, 3)  # big enough now
    assert raw.postprocess_kwargs is None


def test_small_camera_jpeg_is_skipped_for_a_big_enough_working_file(tmp_path: Path) -> None:
    camera = save_jpeg(tmp_path / "A.JPG", (255, 0, 0), size=(800, 600))
    working = save_jpeg(tmp_path / "A.jpg", (0, 255, 0), size=(2000, 1500))
    result = load_preview(photo(working, [camera]))
    assert result.shape == (1125, 1500, 3) and mean_bgr(result) == Near(0, 255, 0)


def test_when_no_source_is_big_enough_the_largest_one_is_used(tmp_path: Path) -> None:
    camera = save_jpeg(tmp_path / "A.JPG", (255, 0, 0), size=(400, 300))
    working = save_jpeg(tmp_path / "A.jpg", (0, 255, 0), size=(800, 600))
    assert load_preview(photo(working, [camera])).shape == (600, 800, 3)


def test_tiff_is_reduced_before_conversion_to_8_bit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nightlab import preview

    working = make_tiff16(tmp_path / "A.tif", height=300, width=400)
    seen: list[tuple[int, ...]] = []
    real = preview._to_8bit

    def spy(image: Any) -> Any:
        seen.append(image.shape)
        return real(image)

    monkeypatch.setattr(preview, "_to_8bit", spy)
    result = load_preview(photo(working), max_side=200)
    assert seen == [(150, 200, 3)] and result.shape == (150, 200, 3)


def test_16_bit_to_8_bit_conversion_is_exact_and_integer() -> None:
    from nightlab.preview import _to_8bit

    values = np.array([[[0, 257, 65535], [128, 32768, 65407]]], dtype=np.uint16)
    out = _to_8bit(values)
    assert out.dtype == np.uint8
    assert out.tolist() == [[[0, 1, 255], [0, 128, 255]]]


# --------------------------------------------------- what the camera shows (`compare`)
def test_camera_view_prefers_the_camera_jpeg_then_tiff_then_the_raw(
    tmp_path: Path, fake_raw: Any
) -> None:
    jpeg = save_jpeg(tmp_path / "A.JPG", (255, 0, 0), size=(80, 60))
    tiff = make_tiff16(tmp_path / "A.tif", height=30, width=40)
    raw_file = tmp_path / "A.ARW"
    raw_file.write_bytes(b"raw")
    raw = fake_raw(FakeRaw())
    view = load_camera_view({"raw": raw_file, "tiff": tiff, "jpeg": jpeg}, 1000)
    assert (view.source, view.path, view.image.shape) == ("jpeg", jpeg, (60, 80, 3))
    view = load_camera_view({"raw": raw_file, "tiff": tiff}, 1000)
    assert (view.source, view.image.shape) == ("tiff", (30, 40, 3))
    assert raw.opened is None  # the RAW is not touched while something else is there


def test_camera_view_of_a_raw_uses_even_a_small_embedded_preview(
    tmp_path: Path, fake_raw: Any
) -> None:
    thumb = SimpleNamespace(format=rawpy.ThumbFormat.JPEG, data=jpeg_bytes((0, 0, 255), (160, 120)))
    raw = fake_raw(FakeRaw(thumb))
    raw_file = tmp_path / "A.ARW"
    raw_file.write_bytes(b"raw")
    view = load_camera_view({"raw": raw_file}, 1000)
    assert view.source == "raw preview" and view.image.shape == (120, 160, 3)
    assert raw.postprocess_kwargs is None


def test_camera_view_of_a_raw_without_preview_is_a_half_size_decode(
    tmp_path: Path, fake_raw: Any
) -> None:
    raw = fake_raw(FakeRaw(error=rawpy.LibRawNoThumbnailError("none")))
    raw_file = tmp_path / "A.ARW"
    raw_file.write_bytes(b"raw")
    view = load_camera_view({"raw": raw_file}, 800)
    assert view.source == "raw decode" and view.image.shape == (500, 800, 3)
    assert raw.postprocess_kwargs is not None and raw.postprocess_kwargs["half_size"] is True


@pytest.mark.parametrize(("flip", "shape"), [(0, (120, 160)), (5, (160, 120)), (6, (160, 120))])
def test_camera_view_turns_a_preview_that_does_not_say_its_orientation(
    tmp_path: Path, fake_raw: Any, flip: int, shape: tuple[int, int]
) -> None:
    thumb = SimpleNamespace(format=rawpy.ThumbFormat.JPEG, data=jpeg_bytes((1, 2, 3), (160, 120)))
    raw = FakeRaw(thumb)
    raw.sizes = SimpleNamespace(flip=flip)  # type: ignore[attr-defined]
    fake_raw(raw)
    raw_file = tmp_path / "A.ARW"
    raw_file.write_bytes(b"raw")
    assert load_camera_view({"raw": raw_file}, 1000).image.shape[:2] == shape


def test_camera_view_does_not_turn_a_preview_twice(tmp_path: Path, fake_raw: Any) -> None:
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 3
    buffer = io.BytesIO()
    top = Image.new("RGB", (160, 120), (255, 255, 255))
    top.paste((0, 0, 0), (0, 60, 160, 120))
    top.save(buffer, format="JPEG", quality=95, exif=exif)
    raw = FakeRaw(SimpleNamespace(format=rawpy.ThumbFormat.JPEG, data=buffer.getvalue()))
    raw.sizes = SimpleNamespace(flip=3)  # type: ignore[attr-defined]
    fake_raw(raw)
    raw_file = tmp_path / "A.ARW"
    raw_file.write_bytes(b"raw")
    image = load_camera_view({"raw": raw_file}, 1000).image
    assert image[10, 80].mean() < 30 and image[110, 80].mean() > 220  # turned once


def test_camera_view_opens_only_regular_files(tmp_path: Path) -> None:
    fifo = tmp_path / "A.jpg"
    os.mkfifo(fifo)
    with pytest.raises(PhotoError, match="not a regular file"):
        load_camera_view({"jpeg": fifo}, 1000)
    with pytest.raises(PhotoError, match="missing"):
        load_camera_view({"jpeg": tmp_path / "gone.jpg"}, 1000)

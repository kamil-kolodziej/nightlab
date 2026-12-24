"""Face detection service (YuNet through OpenCV), with a fake detector."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab import faces
from nightlab.models import ModelError
from tests.onnx_fakes import install_detector, yunet_row


def image(width: int = 200, height: int = 100, value: int = 0) -> Any:
    return np.full((height, width, 3), value, dtype=np.uint8)


def test_faces_are_sorted_by_size(monkeypatch: pytest.MonkeyPatch) -> None:
    install_detector(
        monkeypatch,
        lambda img: [yunet_row(10, 10, 20, 20), yunet_row(80, 20, 60, 60), yunet_row(5, 5, 30, 30)],
    )
    found = faces.detect(image())
    assert [round(f.w) for f in found] == [60, 30, 20]
    top = found[0]
    assert (top.x, top.y, top.w, top.h) == (80, 20, 60, 60)
    assert top.confidence == pytest.approx(0.9)
    assert len(top.landmarks) == 5 and top.landmarks[0] == pytest.approx((98.0, 44.0))
    assert top.area == 3600


def test_no_faces(monkeypatch: pytest.MonkeyPatch) -> None:
    install_detector(monkeypatch, lambda img: [])
    assert faces.detect(image()) == []


def test_large_images_are_reduced_and_boxes_scaled_back(monkeypatch: pytest.MonkeyPatch) -> None:
    detector = install_detector(monkeypatch, lambda img: [yunet_row(100, 50, 200, 200)])
    big = image(4000, 2000)
    found = faces.detect(big)
    assert max(detector.sizes[-1]) == faces.MAX_DETECT_SIDE
    scale = 4000 / faces.MAX_DETECT_SIDE
    assert found[0].x == pytest.approx(100 * scale) and found[0].w == pytest.approx(200 * scale)
    assert found[0].landmarks[0][0] == pytest.approx((100 + 0.3 * 200) * scale)


def test_same_image_hits_the_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    detector = install_detector(monkeypatch, lambda img: [yunet_row(10, 10, 40, 40)])
    first = faces.detect(image())
    again = faces.detect(image().copy())
    assert detector.calls == 1 and again == first
    faces.detect(image(value=7))
    assert detector.calls == 2


def test_cache_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    detector = install_detector(monkeypatch, lambda img: [])
    for value in range(faces.CACHE_SIZE + 3):
        faces.detect(image(value=value))
    faces.detect(image(value=0))  # evicted long ago
    assert detector.calls == faces.CACHE_SIZE + 4


def test_clear_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    detector = install_detector(monkeypatch, lambda img: [])
    faces.detect(image())
    faces.clear_cache()
    faces.detect(image())
    assert detector.calls == 2


def test_cached_result_is_not_shared_mutably(monkeypatch: pytest.MonkeyPatch) -> None:
    install_detector(monkeypatch, lambda img: [yunet_row(10, 10, 40, 40)])
    faces.detect(image()).clear()
    assert len(faces.detect(image())) == 1


def test_scaled_face() -> None:
    face = faces.Face(10, 20, 30, 40, 0.9, ((1.0, 2.0),) * 5)
    scaled = face.scaled(2.0)
    assert (scaled.x, scaled.y, scaled.w, scaled.h) == (20, 40, 60, 80)
    assert scaled.landmarks[0] == (2.0, 4.0)


def test_available_reflects_the_model_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> Path:
        raise ModelError("not downloaded")

    monkeypatch.setattr(faces, "require_model", missing)
    assert faces.available() is False
    monkeypatch.setattr(faces, "require_model", lambda name: Path("/x/yunet.onnx"))
    assert faces.available() is True


def test_missing_model_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> Path:
        raise ModelError("not downloaded")

    faces.clear_cache()
    monkeypatch.setattr(faces, "require_model", missing)
    with pytest.raises(ModelError):
        faces.detect(image())


def test_float_images_are_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    detector = install_detector(monkeypatch, lambda img: [yunet_row(10, 10, 40, 40)])
    float_image = np.full((100, 200, 3), 0.5, dtype=np.float32)
    found = faces.detect(float_image)
    assert len(found) == 1 and detector.calls == 1
    assert faces.detect(float_image.copy()) == found and detector.calls == 1


def test_large_image_is_reduced_before_it_is_hashed(monkeypatch: pytest.MonkeyPatch) -> None:
    install_detector(monkeypatch, lambda img: [])
    hashed: list[int] = []
    import hashlib

    real = hashlib.blake2b

    def spy(data: bytes = b"", **kwargs: Any) -> Any:
        hashed.append(len(data))
        return real(data, **kwargs)

    monkeypatch.setattr(faces.hashlib, "blake2b", spy)
    faces.detect(image(4000, 3000))
    assert hashed and max(hashed) <= faces.MAX_DETECT_SIDE * faces.MAX_DETECT_SIDE * 3


def test_reduced_keeps_at_least_one_pixel_per_side() -> None:
    small, factor = faces._reduced(np.zeros((2050, 1, 3), np.uint8))
    assert small.shape == (faces.MAX_DETECT_SIDE, 1, 3) and factor > 2.0
    wide, _ = faces._reduced(np.zeros((1, 2050, 3), np.float32))
    assert wide.shape == (1, faces.MAX_DETECT_SIDE, 3) and wide.dtype == np.uint8


def _face(w: float, h: float) -> faces.Face:
    return faces.Face(0, 0, w, h, 0.9, ())


def test_filter_applies_width_fraction_and_shorter_side() -> None:
    rule = faces.FaceFilter(min_fraction=0.1, min_side=20)
    shape = (100, 200)  # a face needs a width of at least 20 px and a shorter side of 20 px
    wide_enough = _face(20, 30)
    too_narrow = _face(19, 30)
    too_short = _face(40, 19)
    assert rule.accepts(wide_enough, shape)
    assert not rule.accepts(too_narrow, shape)
    assert not rule.accepts(too_short, shape)
    assert faces.usable([too_narrow, wide_enough, too_short], shape, rule) == [wide_enough]
    assert faces.usable([too_narrow], shape, faces.FaceFilter()) == [too_narrow]

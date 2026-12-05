"""decode_raw logic with a mocked rawpy (CI has no RAW files)."""

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab.tools.develop_basic import decode_raw


def install_fake_rawpy(
    monkeypatch: pytest.MonkeyPatch,
    output: np.ndarray,
    sizes: dict[str, int],  # type: ignore[type-arg]
) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    class FakeRaw:
        def __init__(self) -> None:
            self.sizes = types.SimpleNamespace(**sizes)

        def __enter__(self) -> "FakeRaw":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def postprocess(self, **kwargs: Any) -> np.ndarray:  # type: ignore[type-arg]
            seen.update(kwargs)
            return output

    module = types.ModuleType("rawpy")
    module.imread = lambda path: FakeRaw()  # type: ignore[attr-defined]
    module.ColorSpace = types.SimpleNamespace(sRGB="SRGB")  # type: ignore[attr-defined]
    module.HighlightMode = types.SimpleNamespace(Blend="BLEND")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rawpy", module)
    return seen


def sizes(
    width: int, height: int, flip: int, left: int, top: int, cw: int, ch: int
) -> dict[str, int]:
    return {
        "width": width,
        "height": height,
        "raw_width": width,
        "raw_height": height,
        "flip": flip,
        "crop_left_margin": left,
        "crop_top_margin": top,
        "crop_width": cw,
        "crop_height": ch,
    }


def test_colour_order_range_and_options(monkeypatch: pytest.MonkeyPatch) -> None:
    rgb = np.zeros((4, 6, 3), dtype=np.uint16)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 65535, 32768, 0  # R, G, B
    seen = install_fake_rawpy(monkeypatch, rgb, sizes(6, 4, 0, 0, 0, 0, 0))
    out = decode_raw(Path("x.ARW"))
    assert out.dtype == np.float32 and out.shape == (4, 6, 3)
    assert out[0, 0, 2] == pytest.approx(1.0)  # BGR: red is the last channel
    assert out[0, 0, 1] == pytest.approx(32768 / 65535)
    assert out[0, 0, 0] == 0
    assert seen["use_camera_wb"] is True
    assert seen["no_auto_bright"] is True
    assert seen["output_bps"] == 16
    assert seen["gamma"] == (1, 1)
    assert seen["output_color"] == "SRGB"
    assert seen["highlight_mode"] == "BLEND"


def test_default_crop_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    rgb = np.arange(40 * 60 * 3, dtype=np.uint32).reshape(40, 60, 3) % 65535
    install_fake_rawpy(monkeypatch, rgb.astype(np.uint16), sizes(60, 40, 0, 4, 2, 50, 30))
    out = decode_raw(Path("x.ARW"))
    assert out.shape == (30, 50, 3)
    expected = rgb[2:32, 4:54, ::-1].astype(np.float32) / 65535
    assert np.allclose(out, expected)


@pytest.mark.parametrize(("flip", "k"), [(3, 2), (5, 1), (6, -1)])
def test_crop_follows_orientation(monkeypatch: pytest.MonkeyPatch, flip: int, k: int) -> None:
    sensor = (np.arange(40 * 60) % 60000).astype(np.uint16).reshape(40, 60)
    sensor3 = np.stack([sensor, sensor, sensor], axis=-1)
    rotated = np.rot90(sensor3, k)  # what rawpy returns after applying the RAW orientation
    install_fake_rawpy(
        monkeypatch, np.ascontiguousarray(rotated), sizes(60, 40, flip, 4, 2, 50, 30)
    )
    out = decode_raw(Path("x.ARW"))
    expected = np.rot90(sensor3[2:32, 4:54], k)[..., ::-1].astype(np.float32) / 65535
    assert np.allclose(out, expected)


def test_huge_raw_is_refused_before_decoding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from nightlab.plugin import PhotoError

    rgb = np.zeros((4, 6, 3), dtype=np.uint16)
    big = sizes(6, 4, 0, 0, 0, 0, 0) | {"raw_width": 40000, "raw_height": 30000}
    seen = install_fake_rawpy(monkeypatch, rgb, big)
    with pytest.raises(PhotoError, match="too large"):
        decode_raw(tmp_path / "A.ARW")
    assert not seen

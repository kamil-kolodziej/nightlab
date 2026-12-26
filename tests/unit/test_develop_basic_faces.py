"""`basic` develop: exposure weighted by faces (the detector is mocked, as in the skin tests)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab.tools import develop_basic
from nightlab.tools.base import ToolContext
from nightlab.tools.develop_basic import BasicDevelop, auto_exposure, exposure_gain
from nightlab.tools.imageio import read_image
from tests.conftest import make_source_jpeg
from tests.onnx_fakes import FakeDetector, install_detector, yunet_row

HEIGHT, WIDTH = 240, 320
FACE = (130.0, 60.0, 60.0, 80.0)  # x, y, w, h of the detected face
FACE_LIGHT = 0.15  # scene-linear value of the face: dark next to the background
BACKGROUND = 0.9  # near white


def high_key_scene() -> np.ndarray:  # type: ignore[type-arg]
    """A near-white frame with a darker grey "face" (linear BGR, as `decode_raw` returns)."""
    image = np.full((HEIGHT, WIDTH, 3), BACKGROUND, dtype=np.float32)
    x, y, w, h = (int(v) for v in FACE)
    image[y : y + h, x : x + w] = FACE_LIGHT
    return image


@pytest.fixture
def scene(monkeypatch: pytest.MonkeyPatch) -> np.ndarray:  # type: ignore[type-arg]
    lin = high_key_scene()
    monkeypatch.setattr(develop_basic, "decode_raw", lambda path: lin)
    return lin


def develop(tmp_path: Path, ctx_factory: Any) -> tuple[np.ndarray, ToolContext]:  # type: ignore[type-arg]
    """Run `basic` on the (mocked) decode; the developed image as floats in [0, 1]."""
    raw = tmp_path / "A.ARW"
    raw.write_bytes(b"x")
    src = make_source_jpeg(tmp_path / "A.JPG", iso=100)
    ctx = ctx_factory({}, [src], "raw")
    out = BasicDevelop().run(raw, tmp_path, ctx)
    return read_image(out).astype(np.float32) / 65535.0, ctx


def face_level(image: np.ndarray) -> float:  # type: ignore[type-arg]
    """Mean of the centre of the face in the developed image (it is grey: any channel)."""
    x, y, w, h = (int(v) for v in FACE)
    return float(image[y + h // 4 : y + 3 * h // 4, x + w // 4 : x + 3 * w // 4, 1].mean())


def one_face(monkeypatch: pytest.MonkeyPatch) -> FakeDetector:
    return install_detector(monkeypatch, lambda image: [yunet_row(*FACE)])


def test_face_in_a_high_key_scene_is_not_left_dark(
    tmp_path: Path,
    scene: np.ndarray,  # type: ignore[type-arg]
    ctx_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_detector(monkeypatch, lambda image: [])
    whole_frame, _ = develop(tmp_path, ctx_factory)
    one_face(monkeypatch)
    weighted, _ = develop(tmp_path, ctx_factory)
    # whole-frame metering leaves the face almost black (sRGB value 0.12) ...
    assert face_level(whole_frame) < 0.2
    # ... with the face weight it lands in the mid-tones (about 0.33)
    assert 0.28 <= face_level(weighted) <= 0.5


def test_without_faces_the_result_is_the_whole_frame_exposure(
    tmp_path: Path,
    scene: np.ndarray,  # type: ignore[type-arg]
    ctx_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # no face model at all, then a model that finds nobody: both develop as before
    unmetered, ctx = develop(tmp_path, ctx_factory)
    install_detector(monkeypatch, lambda image: [])
    nothing_found, ctx_found = develop(tmp_path, ctx_factory)
    np.testing.assert_array_equal(nothing_found, unmetered)
    for context in (ctx, ctx_found):
        assert context.applied["face_weight"] == 0
        assert context.applied["face_gain_ev"] == 0
    # the geometric mean of the scene is 0.805: gain 0.11 / 0.805 = 0.137 (-2.87 EV)
    assert ctx_found.applied["exposure_gain_ev"] == pytest.approx(-2.87, abs=0.01)
    assert not any("yunet" in hint for hint in ctx_found.hints)


def test_faces_are_recorded_in_applied(
    tmp_path: Path,
    scene: np.ndarray,  # type: ignore[type-arg]
    ctx_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    one_face(monkeypatch)
    _, ctx = develop(tmp_path, ctx_factory)
    assert 0.5 <= ctx.applied["face_weight"] <= 0.7
    # whole-frame -2.87 EV; the faces (0.15, key 0.18) lift it to about -1.0 EV (gain 0.50)
    assert ctx.applied["face_gain_ev"] == pytest.approx(1.88, abs=0.1)
    assert ctx.applied["exposure_gain_ev"] == pytest.approx(-0.99, abs=0.1)
    assert "face_gain_limited" not in ctx.applied


def test_a_missing_face_model_gives_one_hint_per_run(
    tmp_path: Path,
    scene: np.ndarray,  # type: ignore[type-arg]
    ctx_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(develop_basic, "_faces_hint_given", False)  # a fresh run
    _, first = develop(tmp_path, ctx_factory)
    _, second = develop(tmp_path, ctx_factory)
    assert [h for h in first.hints if "yunet" in h] != []
    assert [h for h in second.hints if "yunet" in h] == []


def test_faces_are_looked_for_on_a_reduced_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ctx_factory: Any,
) -> None:
    big = np.full((1500, 2000, 3), 0.2, dtype=np.float32)
    monkeypatch.setattr(develop_basic, "decode_raw", lambda path: big)
    detector = install_detector(monkeypatch, lambda image: [])
    develop(tmp_path, ctx_factory)
    # nobody is found, so it looks twice (the second time on a lifted copy): both reduced
    assert detector.sizes == [(1024, 768)] * 2


def test_faces_do_not_push_the_brightest_one_percent_into_clipping(
    tmp_path: Path,
) -> None:
    # 2 % of the frame is bright (0.8), the rest mid-dark; the face is very dark and asks for a
    # large lift. Whole-frame metering gives 0.11 / 0.306 = 0.36; the faces alone would take
    # about 2.5, but the bright 1 % may not go above 1.0: 1.0 / 0.8 = 1.25.
    image = np.full((100, 100, 3), 0.3, dtype=np.float32)
    image[:2] = 0.8
    _, gain = auto_exposure(image, 0.11, face_mean=0.02)
    assert gain == pytest.approx(1.25, rel=0.01)
    _, whole = auto_exposure(image, 0.11)
    assert whole == pytest.approx(0.36, rel=0.02)
    assert exposure_gain(image, 0.11, face_mean=0.02).limited is True


def test_the_guard_never_pulls_below_whole_frame_metering() -> None:
    # a dark frame with 1.5 % highlights at 1.0: whole-frame metering already lifts them to
    # about 5.2 (geometric mean 0.0213), so the guard has nothing left to protect and the
    # faces cannot lift further
    image = np.full((100, 100, 3), 0.02, dtype=np.float32)
    image[:1] = 1.0
    image[1, :50] = 1.0
    _, whole = auto_exposure(image, 0.11)
    _, dark_face = auto_exposure(image, 0.11, face_mean=0.01)
    assert whole == pytest.approx(5.2, rel=0.02)
    assert dark_face == pytest.approx(whole)


def test_bright_faces_lower_the_exposure_between_the_two_gains() -> None:
    image = np.full((100, 100, 3), 0.05, dtype=np.float32)
    _, whole = auto_exposure(image, 0.11)  # 2.2
    _, with_face = auto_exposure(image, 0.11, face_mean=0.6)  # faces alone would want 0.3
    assert 0.3 < with_face < whole
    # 40 % whole-frame, 60 % faces in EV: 2.2^0.4 * 0.3^0.6 = 0.66
    assert with_face == pytest.approx(0.66, rel=0.02)


def test_a_face_below_the_size_rule_is_ignored(
    tmp_path: Path,
    scene: np.ndarray,  # type: ignore[type-arg]
    ctx_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_detector(monkeypatch, lambda image: [])
    unmetered, _ = develop(tmp_path, ctx_factory)
    install_detector(monkeypatch, lambda image: [yunet_row(130, 60, 8, 10)])  # 2.5 % of the width
    tiny, ctx = develop(tmp_path, ctx_factory)
    np.testing.assert_array_equal(tiny, unmetered)
    assert ctx.applied["face_weight"] == 0


def test_a_face_the_detector_only_sees_when_lifted_is_still_found(
    tmp_path: Path,
    scene: np.ndarray,  # type: ignore[type-arg]
    ctx_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, y, w, h = (int(v) for v in FACE)

    def dim_faces_are_missed(image: Any) -> list[list[float]]:
        # the detector gets uint8; at whole-frame exposure the face is about 30, lifted by
        # 2 EV about 85
        return [yunet_row(*FACE)] if image[y : y + h, x : x + w].mean() > 60 else []

    detector = install_detector(monkeypatch, dim_faces_are_missed)
    developed, ctx = develop(tmp_path, ctx_factory)
    assert detector.calls == 2
    assert ctx.applied["face_weight"] > 0
    assert 0.28 <= face_level(developed) <= 0.5


def test_no_second_look_when_the_first_finds_a_face(
    tmp_path: Path,
    scene: np.ndarray,  # type: ignore[type-arg]
    ctx_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector = one_face(monkeypatch)
    develop(tmp_path, ctx_factory)
    assert detector.calls == 1


def _dark_with_highlights() -> np.ndarray:  # type: ignore[type-arg]
    """Almost black with 2 % at 0.9: whole-frame metering wants a gain of about 900 (clamped
    to 8), and the geometric mean is dominated by the dark part."""
    image = np.full((100, 100, 3), 1e-4, dtype=np.float32)
    image[:2] = 0.9
    return image


def test_the_blend_starts_from_the_clamped_whole_frame_gain() -> None:
    # whole-frame gain is clamped to 8; faces already at the key (gain 1.0) pull it 60 % of the
    # way in EV: 8^0.4 = 2.3 (not 900^0.4 = 15, which would then be clamped to 8 again)
    exposure = exposure_gain(_dark_with_highlights(), 0.11, face_mean=0.18)
    assert exposure.whole_gain == 8.0
    assert exposure.gain == pytest.approx(2.3, rel=0.01)


def test_limited_is_set_only_when_the_guard_cut_the_gain() -> None:
    # the faces want much more than 8, which is the clamp and also where whole-frame metering is:
    # the guard did not cut anything
    exposure = exposure_gain(_dark_with_highlights(), 0.11, face_mean=0.0001)
    assert exposure.gain == 8.0
    assert exposure.limited is False


def test_a_tiny_face_moves_the_exposure_only_a_little(
    tmp_path: Path,
    scene: np.ndarray,  # type: ignore[type-arg]
    ctx_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 10 x 13 px of 320 x 240: 0.17 % of the frame, the smallest face the size rule lets through.
    # Its weight is 0.6 * (0.0017 - 0.001) / 0.014 = 0.03, so the gain moves 0.03 of the 3.1 EV
    # between whole-frame metering and the face key
    install_detector(monkeypatch, lambda image: [yunet_row(130, 60, 10, 13)])
    scene[60:73, 130:140] = FACE_LIGHT
    _, ctx = develop(tmp_path, ctx_factory)
    assert 0 < ctx.applied["face_weight"] < 0.05
    assert 0 < ctx.applied["face_gain_ev"] < 0.2


def test_a_large_face_has_the_full_weight(
    tmp_path: Path,
    scene: np.ndarray,  # type: ignore[type-arg]
    ctx_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    one_face(monkeypatch)  # 6 % of the frame
    _, ctx = develop(tmp_path, ctx_factory)
    assert ctx.applied["face_weight"] == pytest.approx(0.6)


@pytest.mark.parametrize(
    ("share", "weight"),
    [(0.0, 0.0), (0.0005, 0.0), (0.001, 0.0), (0.008, 0.3), (0.015, 0.6), (0.2, 0.6)],
)
def test_the_weight_rises_linearly_with_the_share_of_the_frame_the_faces_cover(
    share: float, weight: float
) -> None:
    image = np.full((100, 100, 3), 0.05, dtype=np.float32)
    exposure = exposure_gain(image, 0.11, face_mean=0.6, face_share=share)
    assert exposure.face_weight == pytest.approx(weight)

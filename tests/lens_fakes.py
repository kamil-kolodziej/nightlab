"""A fake `lensfunpy` (database and modifier) with simple, invertible lens models."""

from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from nightlab.tools import lens

K_DISTORTION = 0.12  # barrel distortion strength (normalised radius squared)
VIGNETTE = 0.4  # brightness lost in the corners
TCA_SHIFT = 0.002  # relative radial shift of the red and blue channels


def radius2(x: Any, y: Any, width: int, height: int) -> Any:
    cx, cy = (width - 1) / 2, (height - 1) / 2
    half_diagonal2 = cx**2 + cy**2
    return ((x - cx) ** 2 + (y - cy) ** 2) / half_diagonal2


def source_coordinates(
    xs: Any, ys: Any, width: int, height: int, k: float = K_DISTORTION, tca: float = 0.0
) -> tuple[Any, Any]:
    """Where the corrected pixel (xs, ys) comes from in the distorted image."""
    cx, cy = (width - 1) / 2, (height - 1) / 2
    factor = 1 + k * radius2(xs, ys, width, height) + tca
    return cx + (xs - cx) * factor, cy + (ys - cy) * factor


def distort(straight: Any, k: float = K_DISTORTION) -> Any:
    """The image a lens with this distortion would record of the straight scene (float32)."""
    height, width = straight.shape[:2]
    # for every distorted pixel u find the scene point x with f(x) = u (fixed-point iteration)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    px, py = xs.copy(), ys.copy()
    cx, cy = (width - 1) / 2, (height - 1) / 2
    for _ in range(30):
        factor = 1 + k * radius2(px, py, width, height)
        px, py = cx + (xs - cx) / factor, cy + (ys - cy) / factor
    import cv2

    return cv2.remap(
        straight, px.astype(np.float32), py.astype(np.float32), cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )  # fmt: skip


class FakeCamera:
    def __init__(self, crop_factor: float = 1.5, model: str = "EX-100") -> None:
        self.crop_factor = crop_factor
        self.model = model


class FakeLens:
    def __init__(self, model: str) -> None:
        self.model = model


class FakeModifier:
    instances: list["FakeModifier"] = []  # noqa: RUF012
    distortion = True
    vignetting = True
    tca = False

    def __init__(self, lens_: FakeLens, crop: float, width: int, height: int) -> None:
        self.lens, self.crop, self.width, self.height = lens_, crop, width, height
        self.init_args: dict[str, Any] = {}
        self.strips: list[tuple[int, int, int, int]] = []
        FakeModifier.instances.append(self)

    def initialize(self, focal: float, aperture: float, **kwargs: Any) -> None:
        self.init_args = {"focal": focal, "aperture": aperture, **kwargs}

    def apply_color_modification(self, image: Any) -> bool:
        if not self.vignetting:
            return False
        r2 = radius2(
            *np.meshgrid(np.arange(self.width), np.arange(self.height)), self.width, self.height
        )
        image /= (1 - VIGNETTE * r2)[:, :, None].astype(np.float32)
        return True

    def apply_subpixel_geometry_distortion(
        self, xu: float = 0, yu: float = 0, width: int = -1, height: int = -1
    ) -> Any:
        if not self.distortion:
            return None
        self.strips.append((int(xu), int(yu), width, height))
        ys, xs = np.mgrid[int(yu) : int(yu) + height, int(xu) : int(xu) + width].astype(np.float64)
        out = np.empty((height, width, 3, 2), dtype=np.float32)
        for channel, tca in enumerate((TCA_SHIFT, 0.0, -TCA_SHIFT) if self.tca else (0.0,) * 3):
            sx, sy = source_coordinates(xs, ys, self.width, self.height, tca=tca)
            out[:, :, channel, 0], out[:, :, channel, 1] = sx, sy
        return out


class FakeDatabase:
    def __init__(self, lenses: tuple[str, ...], cameras: tuple[str, ...] = ("EX-100",)) -> None:
        self.lenses, self.cameras = lenses, cameras
        #: lensfun's own name for a lens found by its EXIF name (default: the same name)
        self.profile_names: dict[str, str] = {}
        self.lens_queries: list[tuple[str | None, bool]] = []

    def find_cameras(self, maker: str, model: str, loose_search: bool = False) -> list[FakeCamera]:
        if loose_search:  # like lensfun: every camera, best guess first (here: in listed order)
            return [FakeCamera(model=name) for name in self.cameras]
        return [FakeCamera(model=model)] if model in self.cameras else []

    def find_lenses(
        self, camera: FakeCamera, maker: str | None = None, model: str | None = None,
        loose_search: bool = False,
    ) -> list[FakeLens]:  # fmt: skip
        self.lens_queries.append((model, loose_search))
        return [FakeLens(self.profile_names.get(m, m)) for m in self.lenses if m == model]


class FakeLensfun:
    """Stands in for the `lensfunpy` module."""

    def __init__(self, database: FakeDatabase) -> None:
        self._database = database
        self.Modifier = FakeModifier

    def Database(self) -> FakeDatabase:
        return self._database


def install_lensfun(
    monkeypatch: pytest.MonkeyPatch, lenses: tuple[str, ...] = ("Example Zoom 18-55mm",)
) -> FakeDatabase:
    database = FakeDatabase(lenses)
    FakeModifier.instances = []
    FakeModifier.distortion = FakeModifier.vignetting = True
    FakeModifier.tca = False
    lens.clear_database()
    monkeypatch.setattr(lens, "_lensfun", lambda: FakeLensfun(database))
    return database


def sample_meta(**overrides: Any) -> Any:
    from nightlab.tools.exif import Metadata

    values: dict[str, Any] = {
        "make": "EXAMPLE",
        "model": "EX-100",
        "lens_model": "Example Zoom 18-55mm",
        "focal_length": Fraction(18),
        "f_number": Fraction(35, 10),
    }
    values.update(overrides)
    return Metadata(**values)

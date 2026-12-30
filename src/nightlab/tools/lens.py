"""Lens correction with the lensfun database (through `lensfunpy`) or the RAW file's own data.

Corrects vignetting (in place on a copy, linear light), geometric distortion and lateral
chromatic aberration (one resampling per colour channel, in horizontal strips to bound the
memory use). The lens is looked up from the EXIF make, model and lens model. Where lensfun has
nothing to correct with, the distortion and chromatic aberration data that a Sony raw file
stores for the shot are used (`sony_lens`), without vignetting.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from nightlab.tools.exif import Metadata
from nightlab.tools.sony_lens import read_correction, sample_coordinates

log = logging.getLogger(__name__)

DEFAULT_APERTURE = 5.6
#: Pixels resampled at a time (the coordinate arrays take 24 bytes per pixel).
MAX_STRIP_PIXELS = 1_500_000
#: Longest letter suffix of a camera model that is ignored when looking it up.
MAX_SUFFIX = 2
#: `LensResult.profile` for a correction from the RAW file's own data.
SONY_PROFILE = "Sony correction data in the RAW (distortion, chromatic aberration)"

F32 = NDArray[Any]

_DATABASE: Any = None
_DATABASE_ERROR: Exception | None = None


@dataclass
class LensResult:
    """The (possibly unchanged) image, and either the profile used or a hint why not."""

    image: F32
    hint: str | None = None
    profile: str | None = None


def _lensfun() -> Any:
    """The `lensfunpy` module (a seam for tests)."""
    import lensfunpy

    return lensfunpy


def clear_database() -> None:
    """Forget the loaded database (used by tests)."""
    global _DATABASE, _DATABASE_ERROR
    _DATABASE = None
    _DATABASE_ERROR = None


def _database() -> Any:
    """The lensfun database; a failure to load it is remembered for the process."""
    global _DATABASE, _DATABASE_ERROR
    if _DATABASE_ERROR is not None:
        raise _DATABASE_ERROR
    if _DATABASE is None:
        try:
            _DATABASE = _lensfun().Database()
        except Exception as exc:
            _DATABASE_ERROR = exc
            raise
    return _DATABASE


def apply_lens_correction(
    image: F32, meta: Metadata, vignetting: float = 1.0, raw: Path | None = None
) -> LensResult:
    """Correct `image` (linear float32 BGR) for the lens named in `meta`.

    The input array is never modified. Without a usable lens profile the data in `raw` (the
    RAW file of the photo) are used, and without those the same array is returned together
    with a hint. `vignetting` (0 to 1) scales lensfun's vignetting correction: the gain is
    blended linearly, `original * (1 + vignetting * (gain - 1))`.
    """
    if not meta.lens_model:
        return LensResult(image, "lens correction skipped: the lens is not named in the EXIF data")
    if meta.focal_length is None:
        return LensResult(image, "lens correction skipped: focal length unknown")
    try:
        database = _database()
    except ImportError as exc:
        return LensResult(
            image,
            f"lens correction skipped: the Python package lensfunpy could not be imported ({exc})",
        )
    except Exception as exc:
        return LensResult(image, f"lens correction skipped: lensfun database not usable ({exc})")

    camera = _find_camera(database, meta.make or "", meta.model or "")
    if camera is None:
        return _from_raw(image, raw, f"camera not in lensfun database: {meta.make} {meta.model}")
    profiles = database.find_lenses(camera, None, meta.lens_model)
    if not profiles:
        return _from_raw(image, raw, f"lens not in lensfun database: {meta.lens_model}")

    height, width = image.shape[:2]
    aperture = float(meta.f_number) if meta.f_number else DEFAULT_APERTURE
    profile_name = _profile_name(profiles[0], meta.lens_model)
    modifier = _lensfun().Modifier(profiles[0], camera.crop_factor, width, height)
    modifier.initialize(float(meta.focal_length), aperture, pixel_format=np.float32)

    work = image.copy()
    vignetted = bool(modifier.apply_color_modification(work))
    if vignetted and vignetting < 1.0:
        work = image + np.float32(vignetting) * (work - image)
    geometry = _remap(
        work, lambda top, rows: modifier.apply_subpixel_geometry_distortion(0, top, width, rows)
    )
    if geometry is None:
        if not vignetted:
            return _from_raw(image, raw, f"no lens calibration data for {meta.lens_model}")
        if vignetting <= 0.0:
            return _from_raw(
                image,
                raw,
                "lens correction skipped: profile has no distortion data "
                "and vignetting correction is off",
            )
        return LensResult(work, profile=profile_name)
    return LensResult(geometry, profile=profile_name)


def _from_raw(image: F32, raw: Path | None, hint: str) -> LensResult:
    """Correct with the data stored in `raw`; without any, `image` unchanged and `hint`."""
    correction = None if raw is None else read_correction(raw)
    if correction is None:
        return LensResult(image, hint)
    height, width = image.shape[:2]
    corrected = _remap(image, sample_coordinates(correction, width, height))
    if corrected is None:
        return LensResult(image, hint)
    return LensResult(corrected, profile=SONY_PROFILE)


def _profile_name(profile: Any, fallback: str) -> str:
    """The lensfun profile's model name, or the EXIF lens name if the profile has none."""
    return str(profile.model or fallback)


def _find_camera(database: Any, make: str, model: str) -> Any:
    """The lensfun camera for an EXIF make and model, or None.

    Cameras sometimes write a short letter suffix that the database lacks (`EX-100A` for
    `EX-100`), so if the exact search fails, a candidate whose name is the EXIF model minus
    one or two trailing letters is accepted; the longest such name wins.
    """
    exact = database.find_cameras(make, model)
    if exact:
        return exact[0]
    wanted = model.strip().casefold()
    if not wanted:
        return None
    best: Any = None
    best_length = 0
    for candidate in database.find_cameras(make, model, True):
        name = str(candidate.model).strip().casefold()
        suffix = wanted[len(name) :]
        if (
            name
            and wanted.startswith(name)
            and 1 <= len(suffix) <= MAX_SUFFIX
            and suffix.isalpha()
            and len(name) > best_length
        ):
            best, best_length = candidate, len(name)
    return best


def strip_rows(width: int) -> int:
    """Rows per strip: at most `MAX_STRIP_PIXELS` pixels (but always at least one row)."""
    return max(1, MAX_STRIP_PIXELS // max(1, width))


def _remap(image: F32, coordinates: Callable[[int, int], F32 | None]) -> F32 | None:
    """Resample every colour channel on its own; None if there are no coordinates.

    `coordinates(top, rows)` says where the pixels of that strip come from: rows x width x
    3 (R, G, B) x 2 (x, y), or None if the lens has no geometry data.
    """
    height, width = image.shape[:2]
    channels = [np.ascontiguousarray(image[:, :, c]) for c in range(3)]
    out = np.empty_like(image)
    step = strip_rows(width)
    for top in range(0, height, step):
        rows = min(step, height - top)
        coords = coordinates(top, rows)
        if coords is None:
            return None
        for bgr_channel in range(3):
            rgb_channel = 2 - bgr_channel  # the coordinates are in the order R, G, B
            map_x = np.ascontiguousarray(coords[:, :, rgb_channel, 0], dtype=np.float32)
            map_y = np.ascontiguousarray(coords[:, :, rgb_channel, 1], dtype=np.float32)
            out[top : top + rows, :, bgr_channel] = cv2.remap(
                channels[bgr_channel],
                map_x,
                map_y,
                cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
    np.maximum(out, 0.0, out=out)  # bicubic resampling can undershoot next to hard edges
    return out

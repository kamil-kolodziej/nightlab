"""Lens correction with the lensfun database (through `lensfunpy`).

Corrects vignetting (in place on a copy, linear light), geometric distortion and lateral
chromatic aberration (one resampling per colour channel, in horizontal strips to bound the
memory use). The lens is looked up from the EXIF make, model and lens model.
"""

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from nightlab.tools.exif import Metadata

log = logging.getLogger(__name__)

DEFAULT_APERTURE = 5.6
#: Pixels resampled at a time (the coordinate arrays take 24 bytes per pixel).
MAX_STRIP_PIXELS = 1_500_000
#: Longest letter suffix of a camera model that is ignored when looking it up.
MAX_SUFFIX = 2

F32 = NDArray[Any]

#: A version at the end of the name of a lens ("... F3.5-5.6 OSS II", "... GM Mk II").
_VERSION_SUFFIX = re.compile(r"\s+(?:Mk\s+)?(?:II|III|IV|V|VI|VII|VIII|IX|X)$")

_DATABASE: Any = None
_DATABASE_ERROR: Exception | None = None


@dataclass
class LensResult:
    """The (possibly unchanged) image and a hint explaining why it was not corrected."""

    image: F32
    hint: str | None = None
    #: The name of the lens profile that was used; None when nothing was corrected.
    profile: str | None = None
    #: True when the profile is not the one of the lens of the EXIF data (a close model).
    approximate: bool = False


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
    image: F32,
    meta: Metadata,
    vignetting: float = 1.0,
    overrides: Mapping[str, str] | None = None,
) -> LensResult:
    """Correct `image` (linear float32 BGR) for the lens named in `meta`.

    The input array is never modified. Without a usable lens profile the same array is
    returned together with a hint. `vignetting` (0 to 1) scales the vignetting correction:
    the gain is blended linearly, `original * (1 + vignetting * (gain - 1))`.

    `overrides` maps the name of a lens to the name of the profile to use for it, for the
    lenses that are not in the database. When the lens of the EXIF data is not in the
    database either, the profile of the same lens without the version at the end of its
    name is used (`... OSS II` -> `... OSS`); that correction is an approximation, because
    the optics of the two versions are not the same.
    """
    if not meta.lens_model:
        return LensResult(image, "lens correction skipped: the lens is not named in the EXIF data")
    if meta.focal_length is None:
        return LensResult(image, "lens correction skipped: focal length unknown")
    try:
        database = _database()
    except ImportError:
        return LensResult(image, "lens correction skipped: the Python package lensfunpy is missing")
    except Exception as exc:
        return LensResult(image, f"lens correction skipped: lensfun database not usable ({exc})")

    camera = _find_camera(database, meta.make or "", meta.model or "")
    if camera is None:
        return LensResult(image, f"camera not in lensfun database: {meta.make} {meta.model}")
    profiles: list[Any] = database.find_lenses(camera, None, meta.lens_model)
    approximate = False
    notes: list[str] = []
    if not profiles:
        # the profile named in the configuration wins over a close model
        wanted = _override(overrides, meta.lens_model)
        if wanted:
            profiles = _find_lenses(database, camera, wanted)
            if profiles:
                notes.append(
                    f"the profile {wanted!r} named in the configuration was used "
                    f"for the lens {meta.lens_model}"
                )
            else:
                notes.append(
                    f"the profile {wanted!r} named in the configuration for the lens "
                    f"{meta.lens_model} is not in the lensfun database"
                )
    if not profiles:
        # a lens of a newer version: the profile of the older one is close enough
        base = _without_version(meta.lens_model)
        if base and base != meta.lens_model:
            found: list[Any] = database.find_lenses(camera, None, base)
            profiles = found
            approximate = bool(profiles)
            if profiles:
                notes.append(
                    f"the lens {meta.lens_model} is not in the lensfun database; the profile "
                    f"of the close model {base} was used (the optics may differ)"
                )
    if not profiles:
        return LensResult(
            image,
            "; ".join(notes)
            or (
                f"lens not in lensfun database: {meta.lens_model} "
                "(a newer lensfun database may have it: `lensfun-update-data`; a profile can "
                "also be named in the configuration: [options.basic] lens_profiles)"
            ),
        )

    height, width = image.shape[:2]
    aperture = float(meta.f_number) if meta.f_number else DEFAULT_APERTURE
    modifier = _lensfun().Modifier(profiles[0], camera.crop_factor, width, height)
    modifier.initialize(float(meta.focal_length), aperture, pixel_format=np.float32)

    work = image.copy()
    vignetted = bool(modifier.apply_color_modification(work))
    if vignetted and vignetting < 1.0:
        work = image + np.float32(vignetting) * (work - image)
    profile = _profile_name(profiles[0])
    geometry = _remap(work, modifier, width, height)
    if geometry is None:
        if not vignetted:
            return LensResult(
                image,
                "; ".join(notes) or f"no lens calibration data for {meta.lens_model}",
            )
        return LensResult(
            work, profile=profile, approximate=approximate, hint="; ".join(notes) or None
        )
    return LensResult(
        geometry, profile=profile, approximate=approximate, hint="; ".join(notes) or None
    )


def _override(overrides: Mapping[str, str] | None, lens_model: str) -> str | None:
    """The profile named in the configuration for this lens, if there is one."""
    if not overrides:
        return None
    wanted = lens_model.strip().casefold()
    for name, profile in overrides.items():
        if str(name).strip().casefold() == wanted:
            return str(profile)
    return None


def _without_version(lens_model: str) -> str:
    """The name of the lens without the version at the end (`... OSS II` -> `... OSS`)."""
    return _VERSION_SUFFIX.sub("", lens_model.strip())


def _find_lenses(database: Any, camera: Any, name: str) -> list[Any]:
    """The profiles of the database for a name given in the configuration.

    The name may be the name of the lens with the maker in front ("Sony E PZ 16-50mm ..."):
    then the maker is tried as well.
    """
    profiles: list[Any] = database.find_lenses(camera, None, name)
    if profiles:
        return profiles
    maker, _, model = name.strip().partition(" ")
    if maker and model:
        found: list[Any] = database.find_lenses(camera, maker, model)
        return found
    return []


def _profile_name(profile: Any) -> str:
    """The name of a lens profile of the database (lensfun calls it the name of the lens)."""
    return str(getattr(profile, "name", "") or getattr(profile, "model", "") or "unknown lens")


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


def _remap(image: F32, modifier: Any, width: int, height: int) -> F32 | None:
    """Resample distortion and chromatic aberration; None if the lens has no such data."""
    channels = [np.ascontiguousarray(image[:, :, c]) for c in range(3)]
    out = np.empty_like(image)
    step = strip_rows(width)
    for top in range(0, height, step):
        rows = min(step, height - top)
        coords = modifier.apply_subpixel_geometry_distortion(0, top, width, rows)
        if coords is None:
            return None
        for bgr_channel in range(3):
            lensfun_channel = 2 - bgr_channel  # lensfun orders the channels R, G, B
            map_x = np.ascontiguousarray(coords[:, :, lensfun_channel, 0], dtype=np.float32)
            map_y = np.ascontiguousarray(coords[:, :, lensfun_channel, 1], dtype=np.float32)
            out[top : top + rows, :, bgr_channel] = cv2.remap(
                channels[bgr_channel],
                map_x,
                map_y,
                cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
    np.maximum(out, 0.0, out=out)  # bicubic resampling can undershoot next to hard edges
    return out

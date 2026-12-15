"""`lut` tool: applies a 3D LUT from an Adobe/Resolve `.cube` file (trilinear interpolation)."""

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nightlab.tools.base import ToolContext, check_unknown_options, is_nan
from nightlab.tools.editio import load_edit, save_edit
from nightlab.tools.imageio import F32

MIN_SIZE, MAX_SIZE = 2, 65
MAX_FILE_BYTES = 16 * 1024 * 1024
#: Longest line read at once (a data row has three numbers).
MAX_LINE = 4096
STRIP_ROWS = 128


class CubeError(ValueError):
    """A `.cube` file cannot be read or is not supported."""


@dataclass(frozen=True)
class Cube:
    """A 3D LUT. `table[b][g][r]` is the output (R, G, B) for that input grid point."""

    size: int
    table: NDArray[Any]
    domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    domain_max: tuple[float, float, float] = (1.0, 1.0, 1.0)


def parse_cube(path: Path) -> Cube:
    """Parse a 3D `.cube` file (TITLE, comments, LUT_3D_SIZE, DOMAIN_MIN/MAX, data rows).

    The file is read line by line; data rows are refused before the size is known and as soon
    as there are more than `size**3` of them, so a hostile file cannot use much memory.
    """
    name = path.name
    size = 0
    low, high = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    rows: list[tuple[float, float, float]] = []
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise CubeError(f"{name}: file too large (limit {MAX_FILE_BYTES // 2**20} MiB)")
        with path.open(encoding="utf-8", errors="replace") as handle:
            number = 0
            while raw := handle.readline(MAX_LINE + 1):
                number += 1
                if len(raw) > MAX_LINE:
                    raise CubeError(f"{name}: line {number} is too long")
                line = raw.split("#", 1)[0].strip()
                if not line:
                    continue
                parts = line.split()
                keyword = parts[0].upper()
                if keyword == "TITLE":
                    continue
                if keyword == "LUT_1D_SIZE":
                    raise CubeError(f"{name}: 1D LUTs are not supported")
                if keyword == "LUT_3D_SIZE":
                    size = _integer(parts, name, number)
                    if not MIN_SIZE <= size <= MAX_SIZE:
                        raise CubeError(
                            f"{name}: LUT size {size} is not supported ({MIN_SIZE} to {MAX_SIZE})"
                        )
                elif keyword in ("DOMAIN_MIN", "DOMAIN_MAX"):
                    values = _triple(parts[1:], name, number)
                    low, high = (values, high) if keyword == "DOMAIN_MIN" else (low, values)
                elif keyword[0].isalpha():
                    raise CubeError(f"{name}: line {number}: unsupported keyword {parts[0]!r}")
                else:
                    if size == 0:
                        raise CubeError(f"{name}: line {number}: data before LUT_3D_SIZE")
                    rows.append(_triple(parts, name, number))
                    if len(rows) > size**3:
                        raise CubeError(f"{name}: more than {size**3} data rows")
    except OSError as exc:
        raise CubeError(f"cannot read {name}: {exc.strerror or exc}") from exc
    if size == 0:
        raise CubeError(f"{name}: missing LUT_3D_SIZE")
    if any(h <= lo for lo, h in zip(low, high, strict=True)):
        raise CubeError(f"{name}: DOMAIN_MIN must be below DOMAIN_MAX")
    if len(rows) != size**3:
        raise CubeError(f"{name}: expected {size**3} data rows, found {len(rows)}")
    table = np.asarray(rows, dtype=np.float32).reshape(size, size, size, 3)
    return Cube(size, table, low, high)


def _integer(parts: list[str], name: str, number: int) -> int:
    try:
        return int(parts[1])
    except (IndexError, ValueError):
        raise CubeError(f"{name}: line {number}: expected a whole number") from None


def _triple(parts: list[str], name: str, number: int) -> tuple[float, float, float]:
    try:
        values = [float(p) for p in parts]
    except ValueError:
        values = []
    if len(values) != 3 or not all(math.isfinite(v) for v in values):
        raise CubeError(f"{name}: line {number}: expected three numbers")
    return (values[0], values[1], values[2])


_CACHE: dict[tuple[str, int, int, int, int], Cube] = {}


def load_cube(path: Path) -> Cube:
    """`parse_cube`, remembered per file (path, inode, size, modification and change time)."""
    try:
        stat = path.stat()
    except OSError as exc:
        raise CubeError(f"cannot read {path.name}: {exc.strerror or exc}") from exc
    key = (str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    cube = _CACHE.get(key)
    if cube is None:
        cube = parse_cube(path)
        _CACHE.clear()  # one LUT at a time is enough
        _CACHE[key] = cube
    return cube


def apply_cube(image: F32, cube: Cube) -> F32:
    """Apply the LUT to an sRGB-encoded BGR float image; returns a new array in [0, 1]."""
    size = cube.size
    flat = cube.table.reshape(-1, 3)
    low = np.asarray(cube.domain_min, dtype=np.float32)
    span = np.asarray(cube.domain_max, dtype=np.float32) - low
    out = np.empty_like(image)
    for top in range(0, image.shape[0], STRIP_ROWS):
        strip = image[top : top + STRIP_ROWS, :, ::-1]  # BGR -> RGB
        position = np.clip((strip - low) / span, 0.0, 1.0) * np.float32(size - 1)
        base = np.minimum(position.astype(np.int32), size - 2)
        frac = position - base
        r0, g0, b0 = base[..., 0], base[..., 1], base[..., 2]
        fr, fg, fb = (frac[..., i, None] for i in range(3))

        def corner(dr: int, dg: int, db: int, r0: Any = r0, g0: Any = g0, b0: Any = b0) -> Any:
            return flat[((b0 + db) * size + (g0 + dg)) * size + (r0 + dr)]

        c00 = corner(0, 0, 0) * (1 - fr) + corner(1, 0, 0) * fr
        c10 = corner(0, 1, 0) * (1 - fr) + corner(1, 1, 0) * fr
        c01 = corner(0, 0, 1) * (1 - fr) + corner(1, 0, 1) * fr
        c11 = corner(0, 1, 1) * (1 - fr) + corner(1, 1, 1) * fr
        c0 = c00 * (1 - fg) + c10 * fg
        c1 = c01 * (1 - fg) + c11 * fg
        rgb = c0 * (1 - fb) + c1 * fb
        out[top : top + STRIP_ROWS] = rgb[..., ::-1]
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


class LutTool:
    name = "lut"
    steps = frozenset({"style"})
    accepts = frozenset({"tiff", "jpeg"})
    produces: str | None = None
    requires_packages: tuple[str, ...] = ()
    requires_programs: tuple[str, ...] = ()
    requires_models: tuple[str, ...] = ()

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(options, {"file", "strength"})
        value = options.get("file")
        if not isinstance(value, str) or not value.strip():
            errors.append("file is required: the path of a .cube file")
        elif not _path(value).is_absolute():
            errors.append(
                "file must be an absolute path (or start with ~): a relative path would "
                "depend on where nightlab is started"
            )
        else:
            try:
                load_cube(_path(value))
            except CubeError as exc:
                errors.append(f"file: {exc}")
        if "strength" in options:
            strength = options["strength"]
            if (
                isinstance(strength, bool)
                or not isinstance(strength, int | float)
                or is_nan(strength)
                or not 0 <= strength <= 1
            ):
                errors.append("strength must be a number between 0 and 1")
        return errors

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        cube = load_cube(_path(str(ctx.options["file"])))
        strength = float(ctx.options.get("strength", 1.0))
        edit = load_edit(input_path)
        graded = apply_cube(edit.image, cube)
        if strength < 1.0:
            graded = (edit.image * np.float32(1 - strength) + graded * np.float32(strength)).astype(
                np.float32, copy=False
            )
        return save_edit(input_path, out_dir, graded, edit)


def _path(value: str) -> Path:
    return Path(os.path.expanduser(value))

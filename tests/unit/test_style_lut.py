"""The `lut` tool and its `.cube` parser."""

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab.tools.imageio import read_image, write_jpeg, write_tiff16
from nightlab.tools.style_lut import CubeError, LutTool, load_cube, parse_cube


def write_cube(
    path: Path, size: int, mapping: Any, header: str = "", domain: str = "", comment: bool = True
) -> Path:
    """A 3D `.cube` file; `mapping(r, g, b)` (inputs 0..1) returns the output triple."""
    lines = ["# generated for tests"] if comment else []
    if header:
        lines.append(header)
    lines.append(f"LUT_3D_SIZE {size}")
    if domain:
        lines.append(domain)
    lines.append("")
    for b in range(size):
        for g in range(size):
            for r in range(size):
                out = mapping(r / (size - 1), g / (size - 1), b / (size - 1))
                lines.append("{:.6f} {:.6f} {:.6f}".format(*out))
    path.write_text("\n".join(lines) + "\n")
    return path


def identity(r: float, g: float, b: float) -> tuple[float, float, float]:
    return (r, g, b)


def make_input(tmp_path: Path, bgr16: Any) -> Path:
    path = tmp_path / "in" / "L1.tif"
    path.parent.mkdir(exist_ok=True)
    write_tiff16(path, bgr16)
    return path


def apply(tmp_path: Path, bgr16: Any, ctx_factory: Any, **options: Any) -> Any:
    source = make_input(tmp_path, bgr16)
    out_dir = tmp_path / "out"
    out_dir.mkdir(exist_ok=True)
    result = LutTool().run(source, out_dir, ctx_factory(options, [], "tiff"))
    return read_image(result)


def ramp() -> Any:
    levels = np.linspace(0, 65535, 64, dtype=np.uint16)
    row = np.stack([levels, levels[::-1], np.full(64, 30000, dtype=np.uint16)], axis=1)
    return np.repeat(row[None], 8, axis=0)


def test_declaration() -> None:
    tool = LutTool()
    assert tool.name == "lut" and tool.steps == {"style"} and tool.produces is None
    assert tool.accepts == {"tiff", "jpeg"}
    assert not (tool.requires_packages or tool.requires_programs or tool.requires_models)


def test_identity_lut_leaves_the_image_unchanged(tmp_path: Path, ctx_factory: Any) -> None:
    cube = write_cube(tmp_path / "id.cube", 5, identity)
    out = apply(tmp_path, ramp(), ctx_factory, file=str(cube))
    assert out.dtype == np.uint16
    assert np.abs(out.astype(int) - ramp().astype(int)).max() <= 2


def test_invert_lut_inverts(tmp_path: Path, ctx_factory: Any) -> None:
    cube = write_cube(tmp_path / "inv.cube", 3, lambda r, g, b: (1 - r, 1 - g, 1 - b))
    out = apply(tmp_path, ramp(), ctx_factory, file=str(cube))
    assert np.abs(out.astype(int) - (65535 - ramp().astype(int))).max() <= 3


def test_strength_blends_with_the_original(tmp_path: Path, ctx_factory: Any) -> None:
    cube = write_cube(tmp_path / "inv.cube", 3, lambda r, g, b: (1 - r, 1 - g, 1 - b))
    source = np.full((4, 4, 3), 16384, dtype=np.uint16)  # 0.25
    half = apply(tmp_path, source, ctx_factory, file=str(cube), strength=0.5)
    assert np.abs(half.astype(int) - 32768).max() <= 4  # halfway between 0.25 and 0.75
    none = apply(tmp_path, source, ctx_factory, file=str(cube), strength=0)
    assert np.abs(none.astype(int) - 16384).max() <= 1


def test_trilinear_interpolation_between_grid_points(tmp_path: Path, ctx_factory: Any) -> None:
    cube = write_cube(tmp_path / "half.cube", 2, lambda r, g, b: (r / 2, g / 2, b / 2))
    source = np.full((4, 4, 3), 32768, dtype=np.uint16)
    out = apply(tmp_path, source, ctx_factory, file=str(cube))
    assert np.abs(out.astype(int) - 16384).max() <= 3


def test_cube_channel_order_is_rgb_with_red_fastest(tmp_path: Path, ctx_factory: Any) -> None:
    # output red = input blue, output blue = input red
    cube = write_cube(tmp_path / "swap.cube", 3, lambda r, g, b: (b, g, r))
    red_bgr = np.zeros((4, 4, 3), dtype=np.uint16)
    red_bgr[:, :, 2] = 65535  # pure red in BGR order
    out = apply(tmp_path, red_bgr, ctx_factory, file=str(cube))
    assert out[0, 0, 0] > 65000 and out[0, 0, 2] < 500  # now pure blue


def test_jpeg_in_jpeg_out(tmp_path: Path, ctx_factory: Any) -> None:
    cube = write_cube(tmp_path / "id.cube", 3, identity)
    source = tmp_path / "in.jpg"
    write_jpeg(source, np.full((8, 8, 3), 100, dtype=np.uint8), 95)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = LutTool().run(source, out_dir, ctx_factory({"file": str(cube)}, [], "jpeg"))
    assert result.name == "in.jpg" and read_image(result).dtype == np.uint8


def test_parser_reads_title_comments_and_domain(tmp_path: Path) -> None:
    cube = write_cube(
        tmp_path / "d.cube",
        2,
        identity,
        header='TITLE "My look"',
        domain="DOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1",
    )
    lut = parse_cube(cube)
    assert lut.size == 2 and lut.table.shape == (2, 2, 2, 3)
    assert tuple(lut.domain_min) == (0, 0, 0) and tuple(lut.domain_max) == (1, 1, 1)
    assert lut.table[0, 0, 1].tolist() == pytest.approx([1.0, 0.0, 0.0])  # red varies fastest


def test_domain_scales_the_lookup(tmp_path: Path, ctx_factory: Any) -> None:
    # over a domain of 0..0.5 the identity table maps input 0.25 to its middle
    cube = tmp_path / "dom.cube"
    cube.write_text(
        "LUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 0.5 0.5 0.5\n"
        + "\n".join(
            f"{r * 0.5} {g * 0.5} {b * 0.5}" for b in (0, 1) for g in (0, 1) for r in (0, 1)
        )
    )
    source = np.full((4, 4, 3), 16384, dtype=np.uint16)  # 0.25
    out = apply(tmp_path, source, ctx_factory, file=str(cube))
    assert np.abs(out.astype(int) - 16384).max() <= 3


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("LUT_1D_SIZE 4\n0 0 0\n1 1 1\n0 0 0\n1 1 1\n", "1D"),
        ("TITLE x\n0 0 0\n", "LUT_3D_SIZE"),
        ("LUT_3D_SIZE 2\n0 0 0\n1 1 1\n", "expected 8"),
        ("LUT_3D_SIZE 2\n" + "0 x 0\n" * 8, "numbers"),
        ("LUT_3D_SIZE 2\nLUT_3D_INPUT_RANGE 0 1\n", "unsupported keyword 'LUT_3D_INPUT_RANGE'"),
        ("LUT_3D_SIZE 1\n0 0 0\n", "size"),
        ("LUT_3D_SIZE 500\n", "size"),
        ("LUT_3D_SIZE 2\nDOMAIN_MIN 1 1 1\nDOMAIN_MAX 0 0 0\n" + "0 0 0\n" * 8, "DOMAIN"),
        ("LUT_3D_SIZE 2\n" + "0 0 0\n" * 8 + "extra 1 2 3 4\n", "line"),
    ],
)
def test_parser_rejects_bad_files(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "bad.cube"
    path.write_text(content)
    with pytest.raises(CubeError, match=message):
        parse_cube(path)


def test_oversized_file_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write_cube(tmp_path / "big.cube", 2, identity)
    monkeypatch.setattr("nightlab.tools.style_lut.MAX_FILE_BYTES", 10)
    with pytest.raises(CubeError, match="too large"):
        parse_cube(path)


def test_validation(tmp_path: Path) -> None:
    good = write_cube(tmp_path / "id.cube", 2, identity)
    check = LutTool().validate_options
    assert check({"file": str(good), "strength": 0.5}) == []
    assert any("file" in m for m in check({}))  # required
    assert any("cannot read" in m or "not found" in m for m in check({"file": str(tmp_path / "x")}))
    bad = tmp_path / "bad.cube"
    bad.write_text("nonsense\n")
    assert any("bad.cube" in m for m in check({"file": str(bad)}))
    assert check({"file": str(good), "strength": 1.5}) and check({"file": str(good), "nope": 1})
    assert (
        check({"file": 3}) and check({"file": ""}) and check({"file": str(good), "strength": True})
    )


def test_relative_path_is_a_config_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_cube(tmp_path / "rel.cube", 2, identity)
    monkeypatch.chdir(tmp_path)
    errors = LutTool().validate_options({"file": "rel.cube"})
    assert len(errors) == 1 and "absolute" in errors[0] and "where nightlab is started" in errors[0]


def test_validation_expands_the_home_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_cube(tmp_path / "home.cube", 2, identity)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert LutTool().validate_options({"file": "~/home.cube"}) == []


def test_data_rows_before_the_size_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "early.cube"
    path.write_text("0 0 0\nLUT_3D_SIZE 2\n" + "0 0 0\n" * 8)
    with pytest.raises(CubeError, match="before LUT_3D_SIZE"):
        parse_cube(path)


def test_too_many_rows_fail_fast_without_buffering_them(tmp_path: Path) -> None:
    import tracemalloc

    path = tmp_path / "flood.cube"
    path.write_text("LUT_3D_SIZE 2\n" + "0.5 0.5 0.5\n" * 1_000_000)  # about 12 MB
    tracemalloc.start()
    try:
        with pytest.raises(CubeError, match="more than 8 data rows"):
            parse_cube(path)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2_000_000


def test_a_single_endless_line_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "line.cube"
    path.write_text("LUT_3D_SIZE 2\n" + "9" * 100_000)
    with pytest.raises(CubeError, match="line 2 is too long"):
        parse_cube(path)


def test_file_size_limit_is_16_mib() -> None:
    from nightlab.tools import style_lut

    assert style_lut.MAX_FILE_BYTES == 16 * 1024 * 1024


@pytest.mark.parametrize("in_place", [True, False], ids=["rewritten", "replaced"])
def test_a_rewritten_file_with_the_same_size_and_time_is_reloaded(
    tmp_path: Path, in_place: bool
) -> None:
    path = write_cube(tmp_path / "look.cube", 2, lambda r, g, b: (0.1, 0.1, 0.1))
    assert load_cube(path).table[0, 0, 0, 0] == pytest.approx(0.1)
    old = path.stat()
    time.sleep(0.05)  # let the coarse file-system clock move on, so the change time differs
    if in_place:  # like `cp -p`: the same file, new content, the old time put back
        write_cube(path, 2, lambda r, g, b: (0.9, 0.9, 0.9))
    else:  # like `rsync -t`: a new file renamed over the old one
        os.replace(write_cube(tmp_path / "new.cube", 2, lambda r, g, b: (0.9, 0.9, 0.9)), path)
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
    new = path.stat()
    assert (new.st_size, new.st_mtime_ns) == (old.st_size, old.st_mtime_ns)
    assert load_cube(path).table[0, 0, 0, 0] == pytest.approx(0.9)

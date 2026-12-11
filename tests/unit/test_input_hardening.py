"""Absurd option values, table keys, log injection, size caps, gains, clean-up."""

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab.registry import Registry
from nightlab.tools.base import check_number

REGISTRY = Registry.from_entry_points()


def option_names(tool: Any) -> list[str]:
    errors = tool.validate_options({"zzz-not-an-option": 1})
    found = re.search(r"allowed: ([^)]*)\)", errors[0]) if errors else None
    return [n.strip() for n in found.group(1).split(",")] if found else []


# ------------------------------------------------------------------ 5: huge integers
@pytest.mark.parametrize("value", [10**400, -(10**400), 10**30])
def test_no_tool_raises_on_a_huge_integer_option(value: int) -> None:
    checked = 0
    for info in REGISTRY.all():
        tool = REGISTRY.get(info.steps[0], info.name)
        for name in option_names(tool):
            errors = tool.validate_options({name: value})  # must not raise OverflowError
            assert isinstance(errors, list)
            checked += 1
    assert checked > 40


def test_check_number_rejects_huge_integers_cleanly() -> None:
    assert check_number({"x": 10**400}, "x", 0, 1)
    assert check_number({"x": -(10**400)}, "x", 0, 1)
    assert check_number({"x": 10**400}, "x", 0, 1, integer=True)


@pytest.mark.parametrize(
    "key", ["timeout", "context", "threads", "gpu_layers", "preview_side", "ubatch"]
)
def test_vlm_settings_reject_huge_integers(key: str) -> None:
    from nightlab.vlm import parse_vlm_table

    assert any(key in e for e in parse_vlm_table({key: 10**400})[1])


# ------------------------------------------------------------- 6: ISO table keys
@pytest.mark.parametrize("key", ["²", "٣", "1" * 12, "1" * 400, "-5", "0", "1.5", " 8", ""])
def test_strange_iso_table_keys_are_refused(key: str) -> None:
    from nightlab.tools.develop_basic import BasicDevelop

    errors = BasicDevelop().validate_options({"denoise_strength": {key: 0.5}})
    assert any("denoise_strength" in e for e in errors)


def test_ordinary_iso_table_keys_are_accepted() -> None:
    from nightlab.tools.develop_basic import BasicDevelop

    options = {"denoise_strength": {"100": 1.0, "123456789": 0.5}}
    assert BasicDevelop().validate_options(options) == []


# --------------------------------------------------------------- 7: run.log injection
def test_the_run_log_cannot_be_forged_with_newlines_or_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nightlab import cli
    from nightlab.job import Job

    root = tmp_path / ".nightlab"
    root.mkdir()
    handlers: list[logging.Handler] = []
    cli._attach_log_file(Job(tmp_path), handlers, False)
    try:
        logging.getLogger("nightlab").setLevel(logging.INFO)
        logging.getLogger("nightlab.test").info("model said\n2026-01-01 INFO fake: forged \x1b[31m")
    finally:
        cli._teardown_logging(handlers)
    text = (root / "run.log").read_text()
    assert text.count("\n") == 1 and "\x1b" not in text and "\\x0a2026-01-01" in text


# ----------------------------------------------------- 8: size cap for the AI denoisers
def test_the_ai_denoise_cap_is_lower_than_the_general_cap() -> None:
    from nightlab.tools import imageio, rawdenoise

    assert rawdenoise.AI_MAX_PIXELS == 60_000_000 < imageio.MAX_PIXELS


def test_basic_falls_back_to_nlm_for_a_huge_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    from nightlab.tools import develop_basic
    from nightlab.tools.rawdenoise import TooLargeForModel
    from tests.conftest import gradient_bgr, make_source_jpeg

    lin = gradient_bgr(40, 60) * 0.3

    def refuse(path: Path, model: str, strength: float) -> Any:
        raise TooLargeForModel("this RAW has 80 MP; the AI denoise handles at most 60 MP")

    monkeypatch.setattr(develop_basic, "decode_raw_ai", refuse)
    monkeypatch.setattr(develop_basic, "decode_raw", lambda path: lin)
    raw = tmp_path / "A.ARW"
    raw.write_bytes(b"x")
    ctx = ctx_factory({"denoise": "nind"}, [make_source_jpeg(tmp_path / "A.JPG", iso=6400)], "raw")
    out_dir = tmp_path / "o"
    out_dir.mkdir()
    develop_basic.BasicDevelop().run(raw, out_dir, ctx)
    assert any("60 MP" in h and "built-in" in h for h in ctx.hints)
    assert ctx.applied["denoise"]["fallback_from"] == "nind"


def test_decode_raw_ai_checks_the_size_before_denoising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from nightlab.tools import develop_basic
    from nightlab.tools.rawdenoise import TooLargeForModel

    raw_info = types.SimpleNamespace(
        width=9000, height=7000, raw_width=9000, raw_height=7000, flip=0,
        crop_left_margin=0, crop_top_margin=0, crop_width=9000, crop_height=7000,
    )  # fmt: skip

    class Raw:
        sizes = raw_info

        def __enter__(self) -> "Raw":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    module = types.ModuleType("rawpy")
    module.imread = lambda path: Raw()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rawpy", module)
    with pytest.raises(TooLargeForModel, match="63 MP"):
        develop_basic.decode_raw_ai(Path("A.ARW"), "nind", 1.0)


def test_nafnet_refuses_a_huge_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_factory: Any
) -> None:
    from nightlab.plugin import PhotoError
    from nightlab.tools import nafnet
    from nightlab.tools.imageio import write_tiff16

    monkeypatch.setattr("nightlab.tools.rawdenoise.AI_MAX_PIXELS", 1000)
    path = tmp_path / "A.tif"
    write_tiff16(path, np.full((40, 40, 3), 1000, np.uint16))
    with pytest.raises(PhotoError, match=r"at most 0\.0 MP|MP"):
        nafnet.NafnetTool().run(path, tmp_path, ctx_factory({}))


# ----------------------------------------------------------- 9: gain sanity (both paths)
def test_a_tile_whose_scaled_output_explodes_is_not_denoised() -> None:
    from nightlab.tools.rawdenoise import _match_gain_bayer

    out = np.full((3, 1024, 1024), 1e-3, dtype=np.float32)
    out[:, 0, 0] = 1e9  # one huge value: the matched gain would turn it into ~1e6
    packed = np.full((4, 512, 512), 0.2, dtype=np.float32)
    result = _match_gain_bayer(packed, out, (0, 1, 1, 2))
    assert np.abs(result).max() <= 1e3
    assert np.allclose(result, 0.2)  # the upsampled input


def test_negative_scales_still_work_in_range() -> None:
    from nightlab.tools.rawdenoise import _match_gain_bayer

    out = np.full((3, 16, 16), -4000.0, dtype=np.float32)
    out[:, ::2] *= 1.2
    packed = np.full((4, 8, 8), 0.1, dtype=np.float32)
    result = _match_gain_bayer(packed, out, (0, 1, 1, 2))
    assert result.mean() == pytest.approx(0.1, rel=1e-4) and result.max() > 0


def test_the_linear_path_has_the_same_sanity_check() -> None:
    from nightlab.tools.rawdenoise import denoise_linear
    from tests.onnx_fakes import FakeSession

    def compute(feeds: Any) -> list[Any]:
        out = np.full(feeds["input"].shape, 1e-3, dtype=np.float32)
        out[0, :, 0, 0] = 1e9
        return [out]

    session = FakeSession(compute, "input", (1, 3, 512, 512), output_shapes=[(1, 3, 512, 512)])
    image = np.full((40, 40, 3), 0.3, dtype=np.float32)
    assert np.abs(denoise_linear(image, session, 1.0, tile=64, overlap=8) - image).max() < 1e-3


# --------------------------------------------------------------- 11: clean and the cache dir
def test_clean_removes_pidfile_and_logs_without_following_links(tmp_path: Path) -> None:
    from nightlab.job import clean_job
    from tests.unit.test_engine import make_job

    job, _, _ = make_job(tmp_path, ["A.JPG"])
    outside = tmp_path / "outside.txt"
    outside.write_text("keep")
    (job.root / "vlm-server.pid").symlink_to(outside)
    (job.root / "vlm-server.log").write_text("log")
    (job.root / "vlm-server.log.1").symlink_to(outside)
    clean_job(job, [], True, None)
    for name in ("vlm-server.pid", "vlm-server.log", "vlm-server.log.1"):
        assert not (job.root / name).exists() and not (job.root / name).is_symlink()
    assert outside.read_text() == "keep"


def test_model_downloads_sweep_stale_temporary_files_by_strict_name(tmp_path: Path) -> None:
    import hashlib

    from nightlab import models
    from tests.unit.test_models import FakeFetch, make_spec

    payload = b"abc" * 50
    spec = make_spec(payload)
    folder = models.model_path(spec).parent
    folder.mkdir(parents=True)
    stale = [folder / ".tmp-abcd1234", folder / ".tmp-archive-wxyz9876"]
    keep = [folder / ".tmp-mine", folder / "notes.txt", folder / ".lock"]
    for path in (*stale, *keep):
        path.write_text("x")
    (folder / ".tmp-link1234").symlink_to(tmp_path)
    models.ensure_model(spec, fetch=FakeFetch(data=payload))
    assert all(not p.exists() for p in stale) and not (folder / ".tmp-link1234").is_symlink()
    assert (folder / ".tmp-mine").exists() and (folder / "notes.txt").exists()
    assert tmp_path.exists() and hashlib.sha256(payload).hexdigest() == spec.sha256

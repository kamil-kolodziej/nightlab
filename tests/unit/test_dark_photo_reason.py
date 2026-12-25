"""A photo far too dark is rejected as too dark, not as blurry, in either tool order."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from nightlab.cli import main
from tests.helpers import write_config


def make_dark_input(folder: Path) -> Path:
    """A textured photo about -5 EV (a 32nd of the light: mean luma around 4)."""
    folder.mkdir()
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (600, 800, 3), dtype=np.uint8) // 32
    Image.fromarray(pixels, "RGB").save(folder / "night.jpg", format="JPEG", quality=95)
    return folder


def rejection(tmp_path: Path, order: str) -> tuple[str, str]:
    inp = make_dark_input(tmp_path / "in")
    out = tmp_path / "out"
    cfg = write_config(tmp_path / "cfg.toml", cull=order)
    assert main(["run", "--input", str(inp), "--output", str(out), "--config", str(cfg)]) == 0
    report = json.loads((out / ".nightlab" / "report.json").read_text())
    entry = report["rejected"]["night"]
    return entry["tool"], entry["reason"]


@pytest.mark.parametrize(
    ("order", "rejecting_tool"),
    [('["blur", "exposure"]', "blur"), ('["exposure", "blur"]', "exposure")],
)
def test_very_dark_photo_is_rejected_as_too_dark(
    tmp_path: Path, order: str, rejecting_tool: str
) -> None:
    tool, reason = rejection(tmp_path, order)
    assert tool == rejecting_tool
    assert reason.startswith("too dark")


def test_default_pipeline_still_rejects_it_without_exposure(tmp_path: Path) -> None:
    tool, reason = rejection(tmp_path, '["blur"]')
    assert tool == "blur"
    assert reason.startswith("too dark to judge the sharpness (mean luma ")

"""`nightlab compare`: the before/after comparison of a job."""

import json
from pathlib import Path
from typing import Any

from nightlab.compare import compare
from nightlab.config import load_config
from nightlab.engine import run
from nightlab.job import Job, create_job
from nightlab.tools.base import ToolContext
from tests.conftest import make_source_jpeg
from tests.fakes import make_registry
from tests.helpers import write_config


class Applier:
    """Copies the file and records what it applied."""

    name = "applier"
    steps = frozenset({"develop", "export"})
    accepts = frozenset({"jpeg", "tiff", "raw"})

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return []

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        ctx.add_applied({"exposure_gain_ev": 0.25, "lens_correction": True})
        out = out_dir / f"{input_path.stem}{input_path.suffix}"
        out.write_bytes(input_path.read_bytes())
        return out


def make_job(
    tmp_path: Path, names: tuple[str, ...] = ("A.JPG", "B.JPG"), **steps: str
) -> tuple[Job, Path, Any]:
    """A job with real photos in it; returns (job, config_path, registry)."""
    source = tmp_path / "in"
    source.mkdir(parents=True, exist_ok=True)
    for number, name in enumerate(names):
        make_source_jpeg(
            source / name,
            orientation=1,
            size=(64, 48),
            taken=f"2026:01:02 03:{number:02d}:05",
        )
    config_path = write_config(tmp_path / "cfg.toml", develop="applier", export="applier", **steps)
    config = load_config(config_path)
    registry = make_registry(Applier())
    job = create_job(tmp_path / "out", source, config_path, config, registry)
    return job, config_path, registry


def test_the_comparison_writes_the_pictures_and_the_page(tmp_path: Path) -> None:
    job, config_path, registry = make_job(tmp_path)
    run(job, load_config(config_path), registry)
    target = tmp_path / "compare"
    items = compare(job, target)
    assert [item.stem for item in items] == ["A", "B"]
    page = (target / "index.html").read_text(encoding="utf-8")
    assert "A" in page and "B" in page
    for stem in ("A", "B"):
        folder = target / "photos" / stem
        assert (folder / "original.jpg").is_file()
        assert (folder / "result.jpg").is_file()
        assert (folder / "compare.jpg").is_file()
        assert f"photos/{stem}/compare.jpg" in page


def test_the_page_shows_what_the_tools_applied(tmp_path: Path) -> None:
    job, config_path, registry = make_job(tmp_path)
    run(job, load_config(config_path), registry)
    target = tmp_path / "compare"
    compare(job, target)
    page = (target / "index.html").read_text(encoding="utf-8")
    assert "exposure_gain_ev: 0.25" in page
    assert "lens_correction: yes" in page


def test_the_page_shows_the_metadata_of_the_original(tmp_path: Path) -> None:
    job, config_path, registry = make_job(tmp_path)
    run(job, load_config(config_path), registry)
    target = tmp_path / "compare"
    compare(job, target)
    page = (target / "index.html").read_text(encoding="utf-8")
    assert "TESTCAM" in page


def test_a_rejected_photo_is_shown_with_its_reason(tmp_path: Path) -> None:
    job, config_path, registry = make_job(tmp_path, names=("A2.JPG", "B3.JPG"), cull="reject_odd")
    run(job, load_config(config_path), registry)
    target = tmp_path / "compare"
    items = compare(job, target)
    rejected = [item for item in items if item.rejected]
    assert [item.stem for item in rejected] == ["B3"]
    assert rejected[0].reason == "odd number"
    page = (target / "index.html").read_text(encoding="utf-8")
    assert "odd number" in page
    assert "Rejected" in page


def test_a_photo_without_a_result_is_still_shown(tmp_path: Path) -> None:
    job, config_path, registry = make_job(tmp_path, names=("A.JPG",))
    run(job, load_config(config_path), registry)
    target = tmp_path / "compare"
    items = compare(job, target)
    assert len(items) == 1
    assert (target / "photos" / "A" / "original.jpg").is_file()


def test_the_comparison_survives_a_broken_report(tmp_path: Path) -> None:
    job, config_path, registry = make_job(tmp_path)
    run(job, load_config(config_path), registry)
    job.report_path.write_text("{not json", encoding="utf-8")
    target = tmp_path / "compare"
    items = compare(job, target)
    assert len(items) == 2
    assert (target / "index.html").is_file()


def test_the_text_of_the_report_is_escaped(tmp_path: Path) -> None:
    job, config_path, registry = make_job(tmp_path, names=("A.JPG",))
    run(job, load_config(config_path), registry)
    report = json.loads(job.report_path.read_text(encoding="utf-8"))
    report["last_run"]["hints"] = [
        {"photo": "A", "step": "cull", "tool": "blur", "text": "<script>alert(1)</script>"}
    ]
    job.report_path.write_text(json.dumps(report), encoding="utf-8")
    target = tmp_path / "compare"
    compare(job, target)
    page = (target / "index.html").read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page


def test_the_command_writes_the_comparison(tmp_path: Path) -> None:
    from nightlab.cli import main

    job, config_path, registry = make_job(tmp_path)
    run(job, load_config(config_path), registry)
    target = tmp_path / "compare"
    assert main(["compare", "--job", str(job.output), "-o", str(target)]) == 0
    assert (target / "index.html").is_file()


def test_the_command_needs_a_job(tmp_path: Path) -> None:
    from nightlab.cli import main

    assert main(["compare", "--job", str(tmp_path / "nothing"), "-o", str(tmp_path / "out")]) == 1


def test_the_command_refuses_a_small_picture(tmp_path: Path) -> None:
    from nightlab.cli import main

    job, _, _ = make_job(tmp_path)
    args = ["compare", "--job", str(job.output), "-o", str(tmp_path / "out"), "--side", "10"]
    assert main(args) == 1

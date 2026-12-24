import json
import logging
import os
from pathlib import Path

import pytest

from nightlab.config import load_config, validate
from nightlab.engine import run
from nightlab.job import Job, create_job
from nightlab.report import RunReport
from nightlab.steps import README_NAME
from tests.fakes import make_registry
from tests.helpers import make_input, write_config


def make_job(
    tmp_path: Path, names: list[str], extra: str = "", **steps: str
) -> tuple[Job, Path, Path]:
    """Create a job from synthetic input; returns (job, input_dir, config_path)."""
    inp = make_input(tmp_path / "in", names)
    out = tmp_path / "out"
    cfg = write_config(tmp_path / "cfg.toml", extra, **steps)
    config = load_config(cfg)
    registry = make_registry()
    validate(config, registry)
    job = create_job(out, inp, cfg, config, registry)
    return job, inp, cfg


def do_run(job: Job, cfg: Path, dry_run: bool = False) -> RunReport:
    return run(job, load_config(cfg), make_registry(), dry_run=dry_run)


def folder(job: Job, step: str) -> Path:
    return job.step_dir(step)


def listing(path: Path) -> list[str]:
    return sorted(p.name for p in path.iterdir())


def delivered(job: Job) -> list[str]:
    return sorted(p.name for p in job.output.iterdir() if not p.name.startswith("."))


def place(job: Job, step: str, name: str, content: bytes | None = None) -> Path:
    """Simulate the user putting a file (real, or symlink to an import file) into a gate."""
    dest = folder(job, step) / name
    if content is None:
        src = folder(job, "import") / name
        os.symlink(src.resolve(), dest)
    else:
        dest.write_bytes(content)
    return dest


def test_all_none_delivers_working_file_as_real_files(tmp_path: Path) -> None:
    job, inp, cfg = make_job(tmp_path, ["A.ARW", "A.JPG", "B.JPG"])
    report = do_run(job, cfg)
    assert report.ok
    assert delivered(job) == ["A.ARW", "B.JPG"]
    for name in ("A.ARW", "B.JPG"):
        out = job.output / name
        assert out.is_file() and not out.is_symlink()
        assert out.read_bytes() == (inp / name).read_bytes()
    assert report.stats("deliver").new == 2
    assert report.stats("deliver").done == 2
    assert report.stats("develop").done == 2


def test_idempotent(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.ARW", "B.JPG"])
    do_run(job, cfg)
    mtimes = {p.name: p.stat().st_mtime_ns for p in job.output.iterdir() if p.is_file()}
    second = do_run(job, cfg)
    assert all(not s.new for s in second.steps if s.new is not None)
    assert {p.name: p.stat().st_mtime_ns for p in job.output.iterdir() if p.is_file()} == mtimes


def test_done_rule_after_clearing_folders(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG"])
    do_run(job, cfg)
    for step in ("import", "cull", "develop", "local", "style", "retouch", "crop", "export"):
        for p in folder(job, step).iterdir():
            p.unlink()
    report = do_run(job, cfg)
    assert all(not s.new for s in report.steps if s.new is not None)
    # re-adding an already delivered photo to import does nothing either
    os.symlink(job.output / "A.JPG", folder(job, "import") / "A.JPG")
    report = do_run(job, cfg)
    assert all(not s.new for s in report.steps if s.new is not None)
    assert listing(folder(job, "cull")) == []


def test_position_rule(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["Y.jpg"], local="manual")
    (folder(job, "import") / "X.jpg").write_bytes(b"x")
    (folder(job, "develop") / "X.jpg").write_bytes(b"x")
    report = do_run(job, cfg)
    assert report.stats("cull").new == 1  # only Y
    assert report.stats("develop").new == 1
    assert report.stats("local").waiting == 2  # X and Y both wait at the local gate


def test_tool_step_writes_stem_ext_and_leaves_input(tmp_path: Path) -> None:
    job, inp, cfg = make_job(tmp_path, ["A.ARW"], develop="fake_develop")
    do_run(job, cfg)
    assert (folder(job, "develop") / "A.tif").read_bytes() == b"TIFF:" + b"content-of-A.ARW"
    link = folder(job, "import") / "A.ARW"
    assert link.is_symlink()
    assert link.resolve() == (inp / "A.ARW").resolve()
    assert (inp / "A.ARW").read_bytes() == b"content-of-A.ARW"
    assert listing(inp) == ["A.ARW"]


def test_tool_list_order_and_no_temp_files(tmp_path: Path) -> None:
    job, _, cfg = make_job(
        tmp_path,
        ["A.ARW"],
        develop="fake_develop",
        local='["fake_a", "fake_b"]',
        style='["fake_b", "fake_a"]',
    )
    do_run(job, cfg)
    assert (folder(job, "local") / "A.tif").read_bytes().endswith(b"+A+B")
    assert (folder(job, "style") / "A.tif").read_bytes().endswith(b"+A+B+B+A")
    for step in ("develop", "local", "style", "export"):
        assert [p.name for p in folder(job, step).glob("*")] == ["A.tif"]
        assert [p.name for p in folder(job, step).glob(".*")] == []
    assert [p.name for p in job.root.glob(".*")] == []


def test_failing_tool_is_atomic_and_isolated(tmp_path: Path) -> None:
    job, _, cfg = make_job(
        tmp_path,
        ["A.JPG", "B.JPG", "C.JPG"],
        extra='[options.boom]\nfail_id = "B"\n',
        local="boom",
    )
    report = do_run(job, cfg)
    assert not report.ok
    assert report.error_count == 1
    assert report.problems[0].photo == "B"
    assert report.problems[0].step == "local"
    assert "boom" in report.problems[0].message
    assert delivered(job) == ["A.JPG", "C.JPG"]
    assert listing(folder(job, "local")) == ["A.JPG", "C.JPG"]
    assert [p.name for p in folder(job, "local").glob(".*")] == []
    assert report.stats("local").errors == 1
    # position unchanged: B is still only in 03_develop; a re-run retries it
    assert (folder(job, "develop") / "B.JPG").exists()
    again = do_run(job, cfg)
    assert again.error_count == 1


def test_unsupported_kind_passes_through(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG"], develop="fake_develop")
    with caplog.at_level(logging.WARNING):
        report = do_run(job, cfg)
    assert report.ok
    assert (folder(job, "develop") / "A.JPG").is_symlink()
    assert "fake_develop" in caplog.text
    assert delivered(job) == ["A.JPG"]


def test_cull_manual_gate_source_files_rule(tmp_path: Path) -> None:
    job, _, cfg = make_job(
        tmp_path, ["A.ARW", "A.JPG", "B.ARW", "B.JPG"], cull="manual", develop="fake_develop"
    )
    first = do_run(job, cfg)
    assert delivered(job) == []
    assert first.stats("cull").waiting == 2
    assert first.stats("develop").new == 0
    readme = folder(job, "cull") / README_NAME
    assert readme.is_file()
    assert "2" in readme.read_text()

    again = do_run(job, cfg)  # 10: no user action
    assert again.stats("cull").waiting == 2
    assert all(not s.new for s in again.steps if s.new is not None)

    place(job, "cull", "A.JPG")  # only the JPEG twin is placed
    second = do_run(job, cfg)
    assert (folder(job, "develop") / "A.tif").read_bytes() == b"TIFF:content-of-A.ARW"
    assert delivered(job) == ["A.tif"]
    assert second.stats("cull").waiting == 1


def test_photo_added_later_to_gate_only_processes_that_photo(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG", "B.JPG"], cull="manual")
    do_run(job, cfg)
    place(job, "cull", "A.JPG")
    do_run(job, cfg)
    assert delivered(job) == ["A.JPG"]
    place(job, "cull", "B.JPG")
    report = do_run(job, cfg)
    assert delivered(job) == ["A.JPG", "B.JPG"]
    assert report.stats("develop").new == 1
    assert report.stats("deliver").new == 1


def test_file_added_to_import_later(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG"], retouch="manual")
    do_run(job, cfg)
    (folder(job, "import") / "N.jpg").write_bytes(b"new")
    report = do_run(job, cfg)
    assert report.stats("cull").new == 1
    assert report.stats("style").new == 1
    assert report.stats("retouch").waiting == 2
    assert (folder(job, "style") / "N.jpg").is_symlink() or (
        folder(job, "style") / "N.jpg"
    ).exists()
    assert delivered(job) == []


def test_editing_gate_materialises_and_continues(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    job, inp, cfg = make_job(
        tmp_path, ["A.JPG", "B.JPG", "C.ARW"], retouch="manual", develop="fake_develop"
    )
    report = do_run(job, cfg)
    assert report.stats("retouch").waiting == 3
    assert (folder(job, "retouch") / README_NAME).is_file()
    for name in ("A.JPG", "B.JPG"):
        mat = folder(job, "style") / name
        assert mat.is_file() and not mat.is_symlink()
        assert mat.read_bytes() == (inp / name).read_bytes()
        assert (inp / name).read_bytes() == f"content-of-{name}".encode()
        assert (folder(job, "import") / name).is_symlink()  # import link untouched
    mat_c = folder(job, "style") / "C.tif"
    assert mat_c.is_file() and not mat_c.is_symlink()

    place(job, "retouch", "A.JPG", b"edited-A")
    report = do_run(job, cfg)
    assert (job.output / "A.JPG").read_bytes() == b"edited-A"
    assert report.stats("retouch").waiting == 2

    with caplog.at_level(logging.WARNING):
        place(job, "retouch", "C.jpg", b"edited-C-as-jpeg")  # tiff expected, jpeg placed
        do_run(job, cfg)
    assert "C" in caplog.text and "jpeg" in caplog.text
    assert (job.output / "C.jpg").read_bytes() == b"edited-C-as-jpeg"
    assert not (job.output / "C.tif").exists()


def test_deliver_never_overwrites(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "X.jpg").write_bytes(b"precious")
    inp = make_input(tmp_path / "in", ["X.JPG", "Y.JPG"])
    cfg = write_config(tmp_path / "cfg.toml")
    config = load_config(cfg)
    job = create_job(out, inp, cfg, config, make_registry())
    report = do_run(job, cfg)
    assert (out / "X.jpg").read_bytes() == b"precious"
    assert not (out / "X.JPG").exists() or (out / "X.JPG").read_bytes() == b"precious"
    assert listing(folder(job, "cull")) == ["Y.JPG"]
    assert report.stats("deliver").new == 1


def test_output_file_differing_only_in_letter_case_counts_as_the_delivery(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "img_1.jpg").write_bytes(b"precious")
    inp = make_input(tmp_path / "in", ["IMG_1.JPG", "Y.JPG"])
    cfg = write_config(tmp_path / "cfg.toml")
    config = load_config(cfg)
    job = create_job(out, inp, cfg, config, make_registry())
    for _ in range(2):
        with caplog.at_level(logging.WARNING):
            report = do_run(job, cfg)
        assert report.ok and not report.warnings
        assert "not overwritten" not in caplog.text
        assert delivered(job) == ["Y.JPG", "img_1.jpg"]
        assert (out / "img_1.jpg").read_bytes() == b"precious"
    assert listing(folder(job, "cull")) == ["Y.JPG"]  # IMG_1 never entered the steps


def test_deliver_collision_is_not_an_overwrite(tmp_path: Path) -> None:
    """If a file appears in the output root mid-run, it is never replaced."""
    extra = f'[options.saboteur]\ndrop_into = "{tmp_path / "out"}"\n'
    job, _, cfg = make_job(tmp_path, ["A.JPG"], extra, deliver="saboteur")
    report = do_run(job, cfg)
    assert (job.output / "A.jpg").read_bytes() == b"racer"
    assert report.stats("deliver").new == 0
    assert report.ok


def test_deliver_writes_real_file_for_symlink_working_file(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG"])
    do_run(job, cfg)
    assert (folder(job, "export") / "A.JPG").is_symlink()
    out = job.output / "A.JPG"
    assert not out.is_symlink() and out.is_file()


def test_ambiguous_photo_errors_others_continue(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG", "B.JPG"], cull="manual")
    do_run(job, cfg)
    place(job, "cull", "A.JPG", b"one")
    place(job, "cull", "A.jpeg", b"two")
    place(job, "cull", "B.JPG")
    report = do_run(job, cfg)
    assert delivered(job) == ["B.JPG"]
    assert [p.photo for p in report.problems] == ["A"]
    assert "ambiguous" in report.problems[0].message


def test_broken_symlink_errors_others_continue(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG", "B.JPG"])
    link = folder(job, "import") / "A.JPG"
    link.unlink()
    os.symlink(tmp_path / "gone.jpg", link)
    report = do_run(job, cfg)
    assert delivered(job) == ["B.JPG"]
    assert [p.photo for p in report.problems] == ["A"]
    assert report.stats("cull").errors == 1


def test_report_json_and_table(tmp_path: Path) -> None:
    job, _, cfg = make_job(
        tmp_path,
        ["A.JPG", "B.JPG"],
        extra='[options.boom]\nfail_id = "B"\n',
        local="boom",
        retouch="manual",
    )
    report = do_run(job, cfg)
    data = json.loads(job.report_path.read_text())
    steps = {s["step"]: s for s in data["last_run"]["steps"]}
    assert list(steps) == [
        "import",
        "cull",
        "develop",
        "local",
        "style",
        "retouch",
        "crop",
        "export",
        "deliver",
    ]
    assert steps["local"]["errors"] == 1
    assert steps["local"]["tool"] == "boom"
    assert steps["retouch"]["waiting"] == 1
    assert steps["retouch"]["tool"] == "manual"
    assert steps["cull"]["new"] == 2
    assert steps["cull"]["done"] == 2
    assert data["last_run"]["errors"][0]["photo"] == "B"
    assert "boom" in data["last_run"]["errors"][0]["message"]
    header = report.render_table().splitlines()[0].split()
    assert header == ["step", "tool", "done", "new", "rejected", "waiting", "errors"]
    assert len(report.render_table().splitlines()) == 10


def snapshot(root: Path) -> dict[str, tuple[str, int, str | None]]:
    state = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            p = Path(dirpath) / name
            target = os.readlink(p) if p.is_symlink() else None
            state[str(p)] = (
                "d" if p.is_dir() and not p.is_symlink() else "f",
                p.lstat().st_mtime_ns,
                target,
            )
    return state


def test_dry_run_writes_nothing_and_matches_real_run(tmp_path: Path) -> None:
    job, _, cfg = make_job(
        tmp_path,
        ["A.ARW", "B.ARW", "C.ARW", "D.JPG"],
        cull="manual",
        develop="fake_develop",
        local="fake_a",
        retouch="manual",
        export="fake_export",
    )
    do_run(job, cfg)
    place(job, "cull", "A.ARW")
    place(job, "cull", "B.ARW")
    place(job, "cull", "D.JPG")
    do_run(job, cfg)
    place(job, "retouch", "A.tif", b"edit")
    before = snapshot(tmp_path)
    plan = do_run(job, cfg, dry_run=True)
    assert snapshot(tmp_path) == before
    real = do_run(job, cfg)
    for planned, actual in zip(plan.steps, real.steps, strict=True):
        assert (planned.step, planned.new, planned.waiting, planned.errors, planned.done) == (
            actual.step,
            actual.new,
            actual.waiting,
            actual.errors,
            actual.done,
        )
    assert real.stats("deliver").new >= 1
    assert plan.dry_run and not real.dry_run


def test_dry_run_does_not_write_report(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG"])
    do_run(job, cfg, dry_run=True)
    assert not job.report_path.exists()
    assert delivered(job) == []


# helpers ---------------------------------------------------------------------------------------
def test_link_no_overwrite_fallback_without_hardlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nightlab import fileops

    src = tmp_path / "src.bin"
    src.write_bytes(b"new")
    dest = tmp_path / "dest.bin"

    def no_link(*args: object, **kwargs: object) -> None:
        raise PermissionError("hard links not supported")

    monkeypatch.setattr(os, "link", no_link)
    assert fileops.link_no_overwrite(src, dest)
    assert dest.read_bytes() == b"new"
    dest.write_bytes(b"existing")
    assert not fileops.link_no_overwrite(src, dest)
    assert dest.read_bytes() == b"existing"


def test_materialise_broken_symlink_reports_error(tmp_path: Path) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG", "B.JPG"], retouch="manual")
    do_run(job, cfg)  # materialises into 05_style; now break one by hand
    link = folder(job, "style") / "A.JPG"
    link.unlink()
    os.symlink(tmp_path / "gone", link)
    report = do_run(job, cfg)
    assert [p.photo for p in report.problems] == ["A"]
    assert (folder(job, "style") / "B.JPG").is_file()

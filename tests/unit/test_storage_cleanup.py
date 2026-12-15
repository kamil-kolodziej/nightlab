"""Only the latest intermediate is kept, delivered photos are cleaned, and a full disk stops
the run instead of failing every photo."""

import errno
import json
import os
from pathlib import Path
from typing import Any

import pytest

from nightlab import storage
from nightlab.config import load_config, validate
from nightlab.engine import run
from nightlab.job import Job, create_job
from nightlab.storage import DiskSpaceError
from tests.fakes import _Base, make_registry
from tests.helpers import make_input, write_config

STEPS = {
    "develop": "fake_develop",
    "local": "fake_a",
    "style": "fake_b",
}


class FullDisk(_Base):
    """Fails like a write on a full disk."""

    name = "full_disk"
    steps = frozenset({"local"})
    calls: list[str] = []  # noqa: RUF012

    def run(self, input_path: Path, out_dir: Path, ctx: Any) -> Path:
        FullDisk.calls.append(ctx.photo_id)
        raise OSError(errno.ENOSPC, "No space left on device")


def make(
    tmp_path: Path,
    names: list[str],
    storage_table: str = "",
    **steps: str,
) -> tuple[Job, Path]:
    inp = make_input(tmp_path / "in", names)
    cfg = write_config(tmp_path / "cfg.toml", f"[storage]\n{storage_table}\n", **steps)
    config = load_config(cfg)
    registry = make_registry(FullDisk)
    validate(config, registry)
    job = create_job(tmp_path / "out", inp, cfg, config, registry)
    return job, cfg


def go(job: Job, cfg: Path, dry_run: bool = False) -> Any:
    return run(job, load_config(cfg), make_registry(FullDisk), dry_run=dry_run)


def real_files(job: Job, step: str) -> list[str]:
    return sorted(
        p.name
        for p in job.step_dir(step).iterdir()
        if p.is_file() and not p.is_symlink() and not p.name.startswith(".")
    )


def names(job: Job, step: str) -> list[str]:
    return sorted(p.name for p in job.step_dir(step).iterdir() if not p.name.startswith("."))


@pytest.fixture(autouse=True)
def plenty_of_space(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(storage, "free_bytes", lambda path: 500 * 10**9)
    FullDisk.calls.clear()


# ----------------------------------------------------------------- latest intermediate
def test_only_the_latest_intermediate_is_kept(tmp_path: Path) -> None:
    job, cfg = make(tmp_path, ["A.ARW"], "clean_delivered = false", **STEPS)
    report = go(job, cfg)
    assert report.ok
    assert real_files(job, "develop") == []
    assert real_files(job, "local") == []
    assert real_files(job, "style") == ["A.tif"]
    assert (job.step_dir("style") / "A.tif").read_bytes().endswith(b"+A+B")
    assert (job.output / "A.tif").is_file()


def test_keeping_intermediates_restores_every_step(tmp_path: Path) -> None:
    job, cfg = make(
        tmp_path, ["A.ARW"], "keep_intermediates = true\nclean_delivered = false", **STEPS
    )
    go(job, cfg)
    assert real_files(job, "develop") == ["A.tif"]
    assert real_files(job, "local") == ["A.tif"]
    assert real_files(job, "style") == ["A.tif"]


def test_the_chain_of_the_next_step_still_works_after_the_cleanup(tmp_path: Path) -> None:
    job, cfg = make(tmp_path, ["A.ARW", "B.ARW"], "clean_delivered = false", **STEPS)
    go(job, cfg)
    again = go(job, cfg)
    assert again.ok and all(not s.new for s in again.steps if s.new is not None)
    assert sorted(p.name for p in job.output.glob("*.tif")) == ["A.tif", "B.tif"]


def test_a_failing_tool_keeps_the_earlier_file(tmp_path: Path) -> None:
    inp = make_input(tmp_path / "in", ["A.ARW"])
    cfg = write_config(
        tmp_path / "cfg.toml",
        '[storage]\nclean_delivered = false\n[options.boom]\nfail_id = "A"\n',
        develop="fake_develop",
        local="boom",
    )
    config = load_config(cfg)
    registry = make_registry()
    validate(config, registry)
    job = create_job(tmp_path / "out", inp, cfg, config, registry)
    report = go(job, cfg)
    assert not report.ok
    assert real_files(job, "develop") == ["A.tif"]
    assert not (job.output / "A.tif").exists()


def test_a_dry_run_deletes_nothing(tmp_path: Path) -> None:
    job, cfg = make(tmp_path, ["A.ARW"], "clean_delivered = false", **STEPS)
    go(job, cfg)
    snapshot = {p: p.read_bytes() for p in job.root.rglob("*") if p.is_file()}
    go(job, cfg, dry_run=True)
    assert {p: p.read_bytes() for p in job.root.rglob("*") if p.is_file()} == snapshot


# -------------------------------------------------------------- cleanup on delivery
def test_delivered_photos_lose_their_intermediates(tmp_path: Path) -> None:
    job, cfg = make(tmp_path, ["A.ARW", "B.ARW"], **STEPS)
    go(job, cfg)
    for step in ("develop", "local", "style"):
        assert real_files(job, step) == []
    assert sorted(p.name for p in job.output.glob("*.tif")) == ["A.tif", "B.tif"]
    # the imported links are untouched
    assert names(job, "import") == ["A.ARW", "B.ARW"]


def test_the_cleanup_on_delivery_can_be_switched_off(tmp_path: Path) -> None:
    job, cfg = make(tmp_path, ["A.ARW"], "clean_delivered = false", **STEPS)
    go(job, cfg)
    assert real_files(job, "style") == ["A.tif"]


def test_a_photo_that_is_not_delivered_keeps_its_files(tmp_path: Path) -> None:
    # the output name is taken by someone else while the photo is delivered
    inp = make_input(tmp_path / "in", ["A.ARW"])
    out = tmp_path / "out"
    cfg = write_config(
        tmp_path / "cfg.toml",
        f'[options.saboteur]\ndrop_into = "{out}"\n',
        develop="fake_develop",
        deliver="saboteur",
    )
    config = load_config(cfg)
    registry = make_registry()
    validate(config, registry)
    job = create_job(out, inp, cfg, config, registry)
    report = go(job, cfg)
    assert any("already exists" in w for w in report.warnings)
    assert (job.output / "A.jpg").read_bytes() == b"racer"
    assert real_files(job, "develop") == ["A.tif"]


def test_other_photos_are_not_touched(tmp_path: Path) -> None:
    inp = make_input(tmp_path / "in", ["A.ARW", "AB.ARW"])
    cfg = write_config(
        tmp_path / "cfg.toml",
        '[storage]\nclean_delivered = false\n[options.boom]\nfail_id = "AB"\n',
        develop="fake_develop",
        local="boom",
    )
    config = load_config(cfg)
    registry = make_registry()
    validate(config, registry)
    job = create_job(tmp_path / "out", inp, cfg, config, registry)
    report = go(job, cfg)
    assert report.error_count == 1
    # A moved on and lost its old file; AB (same prefix, failed) keeps its own
    assert real_files(job, "develop") == ["AB.tif"]
    assert real_files(job, "local") == ["A.tif"]


# ------------------------------------------------------------------------ exclusions
def test_import_files_are_never_deleted(tmp_path: Path) -> None:
    job, cfg = make(tmp_path, ["A.ARW"], import_tool="copy", **STEPS)
    go(job, cfg)
    assert real_files(job, "import") == ["A.ARW"]
    assert (job.step_dir("import") / "A.ARW").read_bytes() == b"content-of-A.ARW"


def test_gate_folders_and_user_placed_files_are_never_deleted(tmp_path: Path) -> None:
    job, cfg = make(tmp_path, ["A.ARW"], develop="fake_develop", local="manual", style="fake_b")
    go(job, cfg)
    (job.step_dir("local") / "A.tif").write_bytes(b"edited by the user")  # placed in the gate
    go(job, cfg)
    assert (job.step_dir("local") / "A.tif").read_bytes() == b"edited by the user"
    assert (job.output / "A.tif").is_file()


def test_manual_cull_gate_files_are_kept(tmp_path: Path) -> None:
    job, cfg = make(tmp_path, ["A.ARW"], cull="manual", develop="fake_develop")
    go(job, cfg)
    placed = job.step_dir("cull") / "A.ARW"
    placed.unlink(missing_ok=True)
    placed.write_bytes(b"a real file placed in the gate")
    go(job, cfg)
    assert placed.read_bytes() == b"a real file placed in the gate"


def test_rejected_files_are_never_deleted(tmp_path: Path) -> None:
    job, cfg = make(tmp_path, ["A.ARW"], "clean_delivered = false", **STEPS)
    go(job, cfg)
    rejected = job.step_dir("develop") / "_rejected"
    rejected.mkdir()
    (rejected / "A.tif").write_bytes(b"kept")
    (job.step_dir("local") / "A.tif").write_bytes(b"x")
    go(job, cfg)
    assert (rejected / "A.tif").read_bytes() == b"kept"


def test_symlinks_are_not_deleted_and_their_targets_stay(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "precious.tif"
    target.write_bytes(b"precious")
    job, cfg = make(tmp_path, ["A.ARW"], **STEPS)
    link = job.step_dir("develop") / "A.tif"
    link.symlink_to(target)  # a link left in an automatic folder
    go(job, cfg)
    assert target.read_bytes() == b"precious"
    assert link.is_symlink() and os.readlink(link) == str(target)


def test_the_originals_stay(tmp_path: Path) -> None:
    job, cfg = make(tmp_path, ["A.ARW"], **STEPS)
    go(job, cfg)
    assert (tmp_path / "in" / "A.ARW").read_bytes() == b"content-of-A.ARW"


def test_a_pass_through_does_not_delete_what_its_link_points_to(tmp_path: Path) -> None:
    # develop produces a real file; the local tool does not accept it -> a link is made
    job, cfg = make(
        tmp_path, ["A.ARW"], "clean_delivered = false", develop="fake_develop", local="none"
    )
    go(job, cfg)
    assert real_files(job, "develop") == ["A.tif"]
    assert (job.step_dir("local") / "A.tif").resolve() == (job.step_dir("develop") / "A.tif")


def test_unsupported_input_kind_keeps_the_linked_file(tmp_path: Path) -> None:
    # fake_a skips a RAW (not accepted) and passes it through as a link: nothing to delete
    job, cfg = make(tmp_path, ["A.ARW"], "clean_delivered = false", local="fake_a")
    go(job, cfg)
    assert (job.step_dir("local") / "A.ARW").is_symlink()
    assert (tmp_path / "in" / "A.ARW").exists()


# ---------------------------------------------------------------------- disk space
def test_the_run_stops_when_the_free_space_is_below_the_minimum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, cfg = make(tmp_path, ["A.ARW", "B.ARW"], "min_free_gb = 5", **STEPS)
    monkeypatch.setattr(storage, "free_bytes", lambda path: 2 * 10**9)
    with pytest.raises(DiskSpaceError, match=r"not enough disk space: 2\.0 GB free"):
        go(job, cfg)
    data = json.loads(job.report_path.read_text())
    assert data["last_run"]["interrupted"] is True
    assert data["last_run"]["stopped"].startswith("not enough disk space")
    assert real_files(job, "develop") == []  # nothing was started


def test_the_space_is_checked_before_every_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, cfg = make(tmp_path, ["A.ARW", "B.ARW", "C.ARW"], "min_free_gb = 5", **STEPS)
    free = iter([100 * 10**9] * 8 + [1 * 10**9] * 50)  # drops while the run is going
    monkeypatch.setattr(storage, "free_bytes", lambda path: next(free))
    with pytest.raises(DiskSpaceError):
        go(job, cfg)
    report = json.loads(job.report_path.read_text())["last_run"]
    assert report["interrupted"] is True
    assert report["errors"] == []  # one run-level stop, not an error per photo


def test_the_estimated_need_of_the_next_write_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, cfg = make(tmp_path, ["A.ARW"], "min_free_gb = 1", **STEPS)
    monkeypatch.setattr(storage, "free_bytes", lambda path: 3 * 10**9)
    monkeypatch.setattr(storage, "estimate_write_bytes", lambda path: 4 * 10**9)
    with pytest.raises(DiskSpaceError, match=r"need about 5\.0 GB"):
        go(job, cfg)


def test_a_dry_run_does_not_check_the_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, cfg = make(tmp_path, ["A.ARW"], "min_free_gb = 5", **STEPS)
    monkeypatch.setattr(storage, "free_bytes", lambda path: 1)
    assert go(job, cfg, dry_run=True).ok


def test_a_write_error_on_a_full_disk_stops_the_whole_run(tmp_path: Path) -> None:
    job, cfg = make(
        tmp_path, ["A.ARW", "B.ARW", "C.ARW"], develop="fake_develop", local="full_disk"
    )
    with pytest.raises(DiskSpaceError, match="not enough disk space"):
        go(job, cfg)
    assert FullDisk.calls == ["A"]  # not retried for every photo
    data = json.loads(job.report_path.read_text())["last_run"]
    assert data["interrupted"] is True and data["errors"] == []
    # no temporary files are left behind
    assert [p.name for p in job.step_dir("local").glob(".*")] == []


def test_a_full_disk_during_delivery_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, cfg = make(tmp_path, ["A.ARW", "B.ARW"], develop="fake_develop")
    calls = []

    def failing_link(source: Path, target: Path) -> bool:
        calls.append(target.name)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("nightlab.engine.link_no_overwrite", failing_link)
    with pytest.raises(DiskSpaceError):
        go(job, cfg)
    assert calls == ["A.tif"]
    assert (job.step_dir("develop") / "A.tif").is_file()  # nothing was cleaned


def test_other_os_errors_stay_per_photo_errors(tmp_path: Path) -> None:
    class Denied(FullDisk):
        name = "denied"

        def run(self, input_path: Path, out_dir: Path, ctx: Any) -> Path:
            raise PermissionError(errno.EACCES, "denied")

    inp = make_input(tmp_path / "in", ["A.ARW", "B.ARW"])
    cfg = write_config(tmp_path / "cfg.toml", "", develop="fake_develop", local="denied")
    registry = make_registry(Denied)
    config = load_config(cfg)
    validate(config, registry)
    job = create_job(tmp_path / "out", inp, cfg, config, registry)
    report = run(job, config, registry)
    assert report.error_count == 2


# ------------------------------------------------ a full disk never hides behind the report
def test_a_report_that_cannot_be_written_does_not_hide_the_disk_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from nightlab.report import RunReport

    job, cfg = make(tmp_path, ["A.ARW"], "min_free_gb = 5", **STEPS)
    monkeypatch.setattr(storage, "free_bytes", lambda path: 2 * 10**9)

    def full(self: Any, path: Path) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(RunReport, "write_json", full)
    with caplog.at_level("WARNING"), pytest.raises(DiskSpaceError, match="not enough disk space"):
        go(job, cfg)
    assert "partial report" in caplog.text


def test_the_cli_shows_the_disk_message_when_the_report_fails_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from nightlab.cli import main
    from nightlab.registry import Registry
    from nightlab.report import RunReport

    monkeypatch.setattr(Registry, "from_entry_points", classmethod(lambda cls: make_registry()))
    monkeypatch.setattr(storage, "free_bytes", lambda path: 2 * 10**9)

    def full(self: Any, path: Path) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(RunReport, "write_json", full)
    inp = make_input(tmp_path / "in", ["A.jpg"])
    cfg = write_config(tmp_path / "c.toml", local="fake_a")
    assert main(["run", "-i", str(inp), "-o", str(tmp_path / "out"), "-c", str(cfg)]) == 1
    err = capsys.readouterr().err
    error_line = next(line for line in err.splitlines() if line.startswith("error:"))
    assert "not enough disk space" in error_line and "Errno" not in error_line


def test_the_same_goes_for_an_interrupted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nightlab.report import RunReport

    job, cfg = make(tmp_path, ["A.ARW"], develop="fake_develop", local="full_disk")
    monkeypatch.setattr(
        RunReport, "write_json", lambda self, path: (_ for _ in ()).throw(OSError(errno.EIO, "x"))
    )
    with pytest.raises(DiskSpaceError):
        go(job, cfg)


# ------------------------------------------------------------------- import = copy
def copy_job_args(tmp_path: Path, names: list[str]) -> tuple[Path, Path, Any, Any, Path]:
    inp = make_input(tmp_path / "in", names)
    cfg = write_config(tmp_path / "cfg.toml", "[storage]\nmin_free_gb = 5\n", import_tool="copy")
    config = load_config(cfg)
    registry = make_registry()
    validate(config, registry)
    return inp, tmp_path / "out", config, registry, cfg


def test_import_copy_checks_the_free_space(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inp, out, config, registry, cfg = copy_job_args(tmp_path, ["A.ARW", "B.ARW"])
    monkeypatch.setattr(storage, "free_bytes", lambda path: 3 * 10**9)
    with pytest.raises(DiskSpaceError, match="not enough disk space"):
        create_job(out, inp, cfg, config, registry)
    assert not (out / ".nightlab").exists()
    assert [p.name for p in out.glob(".nightlab*")] == []


def test_import_copy_counts_the_size_of_what_it_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inp, out, config, registry, cfg = copy_job_args(tmp_path, ["A.ARW"])
    (inp / "A.ARW").write_bytes(b"x" * 2_000_000)
    monkeypatch.setattr(storage, "free_bytes", lambda path: 5_001_000_000)
    with pytest.raises(DiskSpaceError, match=r"need about 5\.0 GB"):
        create_job(out, inp, cfg, config, registry)
    monkeypatch.setattr(storage, "free_bytes", lambda path: 5_003_000_000)
    assert create_job(out, inp, cfg, config, registry).output == out


def test_import_link_needs_no_space(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inp = make_input(tmp_path / "in", ["A.ARW"])
    cfg = write_config(tmp_path / "cfg.toml", "[storage]\nmin_free_gb = 5\n")
    config = load_config(cfg)
    registry = make_registry()
    monkeypatch.setattr(storage, "free_bytes", lambda path: 1)
    assert create_job(tmp_path / "out", inp, cfg, config, registry).output.exists()


def test_a_full_disk_while_copying_is_a_disk_space_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inp, out, config, registry, cfg = copy_job_args(tmp_path, ["A.ARW"])

    def full(source: Any, target: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("nightlab.tools.importers.shutil.copy2", full)
    with pytest.raises(DiskSpaceError):
        create_job(out, inp, cfg, config, registry)
    assert [p.name for p in out.iterdir()] == []


# ------------------------------------------------------ the output on another filesystem
def test_delivery_checks_the_output_filesystem_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, cfg = make(tmp_path, ["A.ARW"], "min_free_gb = 5", develop="fake_develop")
    job_root = job.root

    def free(path: Path) -> int:
        return 100 * 10**9 if Path(path) == job_root else 1 * 10**9

    monkeypatch.setattr(storage, "free_bytes", free)
    monkeypatch.setattr(storage, "same_filesystem", lambda a, b: False)
    with pytest.raises(DiskSpaceError):
        go(job, cfg)
    assert real_files(job, "develop") == ["A.tif"]
    # on one filesystem the output is not checked separately
    (tmp_path / "second").mkdir()
    job2, cfg2 = make(tmp_path / "second", ["A.ARW"], "min_free_gb = 5", develop="fake_develop")
    root2 = job2.root
    monkeypatch.setattr(
        storage, "free_bytes", lambda path: 100 * 10**9 if Path(path) == root2 else 1 * 10**9
    )
    monkeypatch.setattr(storage, "same_filesystem", lambda a, b: True)
    assert go(job2, cfg2).ok


def test_keeping_intermediates_alone_keeps_everything_after_delivery(tmp_path: Path) -> None:
    job, cfg = make(tmp_path, ["A.ARW"], "keep_intermediates = true", **STEPS)
    go(job, cfg)
    assert real_files(job, "develop") == real_files(job, "local") == ["A.tif"]
    assert real_files(job, "style") == ["A.tif"]


def test_keeping_intermediates_can_still_clean_delivered_photos(tmp_path: Path) -> None:
    job, cfg = make(
        tmp_path, ["A.ARW"], "keep_intermediates = true\nclean_delivered = true", **STEPS
    )
    go(job, cfg)
    assert real_files(job, "develop") == real_files(job, "style") == []


# --------------------------------------------- only what nightlab wrote is ever deleted
def failing_then_fixed(tmp_path: Path, storage_table: str = "") -> tuple[Job, Path, Path]:
    """develop makes A.tif, then `boom` in `local` fails for A; fixing the config reruns it."""
    inp = make_input(tmp_path / "in", ["A.ARW"])
    cfg = write_config(
        tmp_path / "cfg.toml",
        f'[storage]\n{storage_table}\n[options.boom]\nfail_id = "A"\n',
        develop="fake_develop",
        local="boom",
    )
    config = load_config(cfg)
    registry = make_registry()
    validate(config, registry)
    job = create_job(tmp_path / "out", inp, cfg, config, registry)
    return job, cfg, inp


def fix(cfg: Path) -> None:
    cfg.write_text(cfg.read_text().replace('fail_id = "A"', 'fail_id = "none"'))


def test_a_file_the_user_saved_over_ours_survives(tmp_path: Path) -> None:
    job, cfg, _ = failing_then_fixed(tmp_path, "clean_delivered = false")
    assert go(job, cfg).error_count == 1
    mine = job.step_dir("develop") / "A.tif"
    mine.write_bytes(b"retouched by hand in another program")
    fix(cfg)
    assert go(job, cfg).ok
    assert mine.read_bytes() == b"retouched by hand in another program"


def test_a_file_the_user_restored_into_an_automatic_folder_survives(tmp_path: Path) -> None:
    job, cfg, _ = failing_then_fixed(tmp_path, "clean_delivered = false")
    go(job, cfg)
    restored = job.step_dir("local") / "A.tif"
    restored.write_bytes(b"restored from a backup")  # the step before it left nothing there
    (job.step_dir("develop") / "A.tif").unlink()
    fix(cfg)
    go(job, cfg)
    # the photo continues from the restored file: it is the input of the next step
    assert (job.output / "A.tif").read_bytes() == b"restored from a backup"
    assert restored.read_bytes() == b"restored from a backup"


def test_a_placed_file_in_an_automatic_folder_is_not_deleted_by_later_steps(
    tmp_path: Path,
) -> None:
    job, cfg, _ = failing_then_fixed(tmp_path, "clean_delivered = false")
    go(job, cfg)
    (job.step_dir("develop") / "A.tif").unlink()
    placed = job.step_dir("develop") / "A.tif"
    placed.write_bytes(b"placed by the user")  # never written by nightlab
    fix(cfg)
    go(job, cfg)
    assert placed.read_bytes() == b"placed by the user"


def test_delivery_cleanup_leaves_user_files_alone_too(tmp_path: Path) -> None:
    job, cfg = make(tmp_path, ["A.ARW"], **STEPS)
    go(job, cfg)
    assert real_files(job, "style") == []
    user = job.step_dir("develop") / "A.jpg"
    user.write_bytes(b"mine")  # same stem, other kind, not written by nightlab
    (job.output / "A.tif").unlink()
    go(job, cfg)
    assert user.read_bytes() == b"mine"


def test_redo_after_cleanup_starts_from_the_source(tmp_path: Path) -> None:
    job, cfg = make(tmp_path, ["A.ARW"], **STEPS)
    go(job, cfg)
    delivered = job.output / "A.tif"
    first = delivered.read_bytes()
    delivered.unlink()  # redo this photo
    report = go(job, cfg)
    assert report.ok and delivered.read_bytes() == first
    assert report.stats("develop").new == 1  # it was developed again from the original


def test_dangling_links_are_cleaned_with_the_files_they_pointed_to(tmp_path: Path) -> None:
    job, cfg = make(
        tmp_path,
        ["A.ARW"],
        "clean_delivered = false",
        develop="fake_develop",
        local="none",
        style="fake_b",
    )
    go(job, cfg)
    assert real_files(job, "style") == ["A.tif"]
    assert not (job.step_dir("local") / "A.tif").is_symlink()  # pointed to the old develop file
    assert names(job, "local") == []


def test_links_that_point_outside_the_job_are_left(tmp_path: Path) -> None:
    job, cfg = make(
        tmp_path, ["A.ARW"], "clean_delivered = false", develop="fake_develop", local="none"
    )
    outside = tmp_path / "gone.tif"
    (job.step_dir("local") / "A.jpg").symlink_to(outside)  # broken, but not ours
    go(job, cfg)
    assert (job.step_dir("local") / "A.jpg").is_symlink()


def test_the_published_record_does_not_grow_without_cleanup(tmp_path: Path) -> None:
    job, cfg = make(tmp_path, ["A.ARW"], **STEPS)
    go(job, cfg)
    recorded = json.loads((job.root / "published.json").read_text())["files"]
    assert recorded == {}  # everything was cleaned and forgotten


# ------------------------------------------------ the record is written once per photo and step
def test_the_published_record_is_not_rewritten_for_every_single_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = [f"P{i}.ARW" for i in range(6)]
    job, cfg = make(tmp_path, names, **STEPS)
    writes: list[str] = []
    real = os.replace

    def counting(source: Any, target: Any) -> None:
        if Path(target).name == "published.json":
            writes.append(str(target))
        real(source, target)

    monkeypatch.setattr("nightlab.published.os.replace", counting)
    go(job, cfg)
    # three publishing steps and the delivery per photo: one write each at most
    assert 0 < len(writes) <= len(names) * 4


def test_the_record_is_saved_when_the_run_is_stopped(tmp_path: Path) -> None:
    job, cfg = make(
        tmp_path, ["A.ARW", "B.ARW"], "keep_intermediates = true\nclean_delivered = true",
        develop="fake_develop", local="full_disk",
    )  # fmt: skip
    with pytest.raises(DiskSpaceError):
        go(job, cfg)
    recorded = json.loads((job.root / "published.json").read_text())["files"]
    assert "03_develop/A.tif" in recorded


@pytest.mark.parametrize("storage_table", ["clean_delivered = false", "keep_intermediates = true"])
def test_redo_with_kept_intermediates_needs_the_step_files_deleted(
    tmp_path: Path, storage_table: str
) -> None:
    job, cfg = make(tmp_path, ["A.ARW", "B.ARW"], storage_table, **STEPS)
    go(job, cfg)
    delivered = job.output / "A.tif"
    delivered.unlink()  # not enough: the kept result is delivered again, no step runs
    report = go(job, cfg)
    assert report.ok and delivered.is_file()
    assert report.stats("develop").new == 0
    # the README procedure: delete the output file and the photo's files in 03_develop-08_export
    delivered.unlink()
    for step in ("develop", "local", "style", "retouch", "crop", "export"):
        for path in job.step_dir(step).iterdir():
            if path.name.startswith("A."):
                path.unlink()
    report = go(job, cfg)
    assert report.ok and delivered.is_file()
    assert (report.stats("develop").new, report.stats("style").new) == (1, 1)
    assert (job.output / "B.tif").is_file()

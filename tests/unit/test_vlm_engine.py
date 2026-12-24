"""The engine opens the VLM session, collects what the tools report and stops the server."""

import json
from pathlib import Path
from typing import Any

import pytest

from nightlab import vlm
from nightlab.clean import clean_job, sweep_stale
from nightlab.config import load_config, validate
from nightlab.engine import run
from nightlab.job import Job, create_job
from nightlab.vlm import VlmStartError
from tests.fakes import make_registry
from tests.helpers import make_input, write_config
from tests.vlm_fakes import AskingJudge, AskingTool, FakeServer, FakeTransport

GOOD = {"score": 6}


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> FakeServer:
    fake = FakeServer(FakeTransport([GOOD]))
    monkeypatch.setattr("nightlab.vlm.runtime.default_server_factory", lambda settings: fake)
    return fake


def registry() -> Any:
    return make_registry(AskingJudge, AskingTool)


def make_job(tmp_path: Path, names: list[str], **steps: str) -> tuple[Job, Path, Path]:
    inp = make_input(tmp_path / "in", names)
    cfg = write_config(tmp_path / "cfg.toml", "", **steps)
    config = load_config(cfg)
    validate(config, registry())
    return create_job(tmp_path / "out", inp, cfg, config, registry()), inp, cfg


def run_job(job: Job, cfg: Path, dry_run: bool = False) -> Any:
    return run(job, load_config(cfg), registry(), dry_run=dry_run)


def report_json(job: Job) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(job.report_path.read_text())
    return data


def test_session_serves_the_tools_and_stops_the_server(tmp_path: Path, server: FakeServer) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG", "B.JPG"], cull="asking_judge")
    report = run_job(job, cfg)
    assert report.ok
    assert server.starts == 1 and server.stops == 1
    with pytest.raises(vlm.VlmError):
        vlm.active_runtime()  # the session is over
    last = report_json(job)["last_run"]
    assert last["vlm"]["model"] == "qwen3-vl-8b-q4km"
    # both photos have the same bytes-derived key? no: stems differ, so two requests
    assert last["vlm"]["requests"] == 2 and last["vlm"]["server_stopped"]
    assert last["applied"]["A"]["cull"]["asking_judge"] == {"answer": GOOD}
    assert report.scores["A"]["vlm_score"] == 6


def test_report_adopts_the_tool_applied_data_for_processing_tools(
    tmp_path: Path, server: FakeServer
) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG"], local="asking_tool")
    run_job(job, cfg)
    assert report_json(job)["last_run"]["applied"]["A"]["local"]["asking_tool"] == {"answer": GOOD}


def test_the_cache_is_kept_in_the_job_and_clean_removes_it(
    tmp_path: Path, server: FakeServer
) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG"], cull="asking_judge")
    run_job(job, cfg)
    cache = job.root / "vlm-cache"
    assert cache.is_dir() and any(cache.iterdir())
    clean_job(job, [], True, None)
    assert not cache.exists()


def test_cache_hits_are_counted_and_no_server_is_started(
    tmp_path: Path, server: FakeServer
) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG"], cull="asking_judge")
    run_job(job, cfg)
    # forget the job's progress but keep the cache: run the same photo again from scratch
    for step in ("cull", "develop", "local", "style", "retouch", "crop", "export"):
        for entry in job.step_dir(step).iterdir():
            entry.unlink()
    for entry in job.output.iterdir():
        if not entry.name.startswith("."):
            entry.unlink()
    server.starts = 0
    run_job(job, cfg)
    last = report_json(job)["last_run"]
    assert last["vlm"]["cache_hits"] == 1 and server.starts == 0


def test_fallbacks_are_counted_per_step_and_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeServer(FakeTransport(["bad", "bad", "bad"]))
    monkeypatch.setattr("nightlab.vlm.runtime.default_server_factory", lambda settings: fake)
    job, _, cfg = make_job(tmp_path, ["A.JPG"], cull="asking_judge")
    report = run_job(job, cfg)
    assert report.ok  # the tool fell back; the photo is not an error
    last = report_json(job)["last_run"]
    assert [p["attempt"] for p in last["vlm"]["problems"]] == [1, 2, 3]
    assert last["vlm"]["problems"][-1]["fallback"] is True
    cull = next(s for s in last["steps"] if s["step"] == "cull")
    assert cull["vlm_fallbacks"] == 1
    assert "vlm problems (3):" in report.render(show_hints=False)


def test_dry_run_opens_no_session_and_starts_nothing(tmp_path: Path, server: FakeServer) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG"], cull="asking_judge")
    report = run_job(job, cfg, dry_run=True)
    assert server.starts == 0 and report.vlm is None


def test_config_without_vlm_tools_has_no_vlm_section(tmp_path: Path, server: FakeServer) -> None:
    job, _, cfg = make_job(tmp_path, ["A.JPG"])
    report = run_job(job, cfg)
    assert report.vlm is None and "vlm" not in report_json(job)["last_run"]
    assert server.starts == 0


def test_start_failure_aborts_the_run_with_a_partial_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeServer(FakeTransport([GOOD]), fail_start="llama-server exited with code 3")
    monkeypatch.setattr("nightlab.vlm.runtime.default_server_factory", lambda settings: fake)
    job, _, cfg = make_job(tmp_path, ["A.JPG", "B.JPG"], cull="asking_judge")
    with pytest.raises(VlmStartError, match="exited with code 3"):
        run_job(job, cfg)
    assert fake.starts == 1  # not retried for the second photo
    data = report_json(job)["last_run"]
    assert data["interrupted"] is True


def test_interrupt_stops_the_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeServer(FakeTransport([KeyboardInterrupt()]))
    monkeypatch.setattr("nightlab.vlm.runtime.default_server_factory", lambda settings: fake)
    job, _, cfg = make_job(tmp_path, ["A.JPG"], cull="asking_judge")
    with pytest.raises(KeyboardInterrupt):
        run_job(job, cfg)
    assert fake.stops == 1


def test_clean_removes_the_cache_without_following_a_symlink(tmp_path: Path) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG"])
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("x")
    (job.root / "vlm-cache").symlink_to(outside)
    clean_job(job, [], True, None)
    assert (outside / "keep.txt").exists() and not (job.root / "vlm-cache").exists()
    (job.root / "vlm-cache").mkdir()
    (job.root / "vlm-cache" / "k.json").write_text("{}")
    clean_job(job, [], True, None)
    assert not (job.root / "vlm-cache").exists()


def test_sweep_removes_temporary_cache_files_only(tmp_path: Path) -> None:
    job, _, _ = make_job(tmp_path, ["A.JPG"])
    cache = job.root / "vlm-cache"
    cache.mkdir()
    (cache / ".tmp-abcd1234").write_text("x")
    (cache / "key.json").write_text("{}")
    (cache / ".tmp-mine").write_text("user file")
    sweep_stale(job)
    assert sorted(p.name for p in cache.iterdir()) == [".tmp-mine", "key.json"]

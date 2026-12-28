"""Report schema, rejected-state synchronisation, hints and the console summary."""

import errno
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from nightlab.cli import main
from nightlab.config import load_config, parse_config
from nightlab.engine import run
from nightlab.registry import Registry
from nightlab.report import RejectedEntry, RunReport, StepStats
from nightlab.tools.base import JudgeInput, ToolContext, Verdict
from tests.fakes import Noted, Recorder, RejectOdd, make_registry
from tests.helpers import make_input, write_config
from tests.unit.test_engine import delivered, do_run, folder, make_job
from tests.unit.test_report_groups import go, make


def read_report(job: Any) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(job.report_path.read_text())
    return data


def four(tmp_path: Path, extra: str = "", **steps: str):  # type: ignore[no-untyped-def]
    return make_job(tmp_path, ["P1.JPG", "P2.JPG", "P3.JPG", "P4.JPG"], extra, **steps)


# ------------------------------------------------------------------------ schema
def test_report_schema_version_2(tmp_path: Path) -> None:
    job, _, cfg = four(tmp_path, cull="reject_odd")
    do_run(job, cfg)
    data = read_report(job)
    assert data["version"] == 2
    assert set(data) == {"version", "last_run", "rejected"}
    last = data["last_run"]
    assert set(last) == {
        "started",
        "finished",
        "dry_run",
        "interrupted",
        "steps",
        "errors",
        "warnings",
        "hints",
        "scores",
        "score_steps",
    }
    assert last["dry_run"] is False and last["interrupted"] is False
    assert re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$", last["started"])
    assert last["finished"] >= last["started"]
    cull = next(s for s in last["steps"] if s["step"] == "cull")
    assert list(cull) == ["step", "tool", "done", "new", "rejected", "waiting", "errors"]
    assert (cull["tool"], cull["new"], cull["rejected"]) == ("reject_odd", 2, 2)


def test_rejected_section_describes_current_set(tmp_path: Path) -> None:
    job, _, cfg = four(tmp_path, cull="reject_odd")
    do_run(job, cfg)
    rejected = read_report(job)["rejected"]
    assert sorted(rejected) == ["P1", "P3"]
    entry = rejected["P1"]
    assert set(entry) == {"step", "tool", "reason", "scores", "since"}
    assert (entry["step"], entry["tool"], entry["reason"]) == ("cull", "reject_odd", "odd number")
    assert entry["scores"] == {"odd": 1.0}
    assert re.match(r"\d{4}-\d\d-\d\dT", entry["since"])


def test_rejected_entries_are_carried_over(tmp_path: Path) -> None:
    job, inp, cfg = four(tmp_path, cull="reject_odd")
    do_run(job, cfg)
    first = read_report(job)["rejected"]
    (inp / "P5.JPG").write_bytes(b"five")
    os.symlink(inp / "P5.JPG", folder(job, "import") / "P5.JPG")
    do_run(job, cfg)
    second = read_report(job)["rejected"]
    assert sorted(second) == ["P1", "P3", "P5"]
    assert second["P1"] == first["P1"] and second["P3"] == first["P3"]
    last = read_report(job)["last_run"]
    assert next(s for s in last["steps"] if s["step"] == "cull")["rejected"] == 1


def test_rejected_entries_disappear_when_restored_or_deleted(tmp_path: Path) -> None:
    job, _, cfg = four(tmp_path, cull="reject_odd")
    do_run(job, cfg)
    os.rename(folder(job, "cull") / "_rejected" / "P1.JPG", folder(job, "cull") / "P1.JPG")
    (folder(job, "cull") / "_rejected" / "P3.JPG").unlink()
    write_config(cfg, cull="none")  # P3 is no longer rejected when it is evaluated again
    do_run(job, cfg)
    assert read_report(job)["rejected"] == {}


def test_missing_previous_entry_gets_unknown_reason(tmp_path: Path) -> None:
    job, _, cfg = four(tmp_path, cull="reject_odd")
    do_run(job, cfg)
    job.report_path.unlink()
    report = do_run(job, cfg)
    rejected = read_report(job)["rejected"]
    assert sorted(rejected) == ["P1", "P3"]
    assert rejected["P1"]["reason"] == "unknown (report lost)"
    assert rejected["P1"]["step"] == "cull" and rejected["P1"]["scores"] == {}
    assert rejected["P1"]["since"]
    assert report.warnings == []


def test_unreadable_previous_report_is_a_warning(tmp_path: Path) -> None:
    job, _, cfg = four(tmp_path, cull="reject_odd")
    do_run(job, cfg)
    job.report_path.write_text("{ this is not json")
    report = do_run(job, cfg)
    assert report.ok
    assert any("report.json" in w for w in report.warnings)
    assert read_report(job)["rejected"]["P1"]["reason"] == "unknown (report lost)"


def test_old_format_report_is_replaced_without_warning(tmp_path: Path) -> None:
    job, _, cfg = four(tmp_path, cull="reject_odd")
    job.report_path.write_text('{"finished_at": "2025-01-01T00:00:00+00:00", "steps": []}\n')
    report = do_run(job, cfg)
    assert report.warnings == [] and read_report(job)["version"] == 2


def test_scores_and_hints_from_judges_and_tools(tmp_path: Path) -> None:
    job, _, cfg = four(tmp_path, cull="reject_odd", develop="scorer")
    do_run(job, cfg)
    last = read_report(job)["last_run"]
    assert last["scores"]["P1"] == {"odd": 1.0}  # rejected before the tool ran
    assert last["scores"]["P2"] == {"odd": 0.0, "quality": 0.5}
    hints = {(h["photo"], h["step"], h["tool"]): h["text"] for h in last["hints"]}
    assert hints[("P1", "cull", "reject_odd")] == "looks odd"
    assert hints[("P2", "develop", "scorer")] == "scorer hint for P2"
    assert set(last["hints"][0]) == {"photo", "step", "tool", "text"}


def test_hints_disabled_stores_no_hints_but_keeps_scores(tmp_path: Path) -> None:
    job, _, cfg = four(tmp_path, "[hints]\nenabled = false\n", cull="reject_odd", develop="scorer")
    report = do_run(job, cfg)
    assert report.hints == []
    last = read_report(job)["last_run"]
    assert last["hints"] == [] and last["scores"]["P2"]["quality"] == 0.5


def test_hint_steps_filter(tmp_path: Path) -> None:
    job, _, cfg = four(
        tmp_path, '[hints]\nsteps = ["develop"]\n', cull="reject_odd", develop="scorer"
    )
    do_run(job, cfg)
    hints = read_report(job)["last_run"]["hints"]
    assert hints and {h["step"] for h in hints} == {"develop"}


def test_interrupted_run_keeps_the_rejected_section(tmp_path: Path) -> None:
    job, _, cfg = four(tmp_path, cull="reject_odd", local="interrupter")
    with pytest.raises(KeyboardInterrupt):
        do_run(job, cfg)
    data = read_report(job)
    assert data["last_run"]["interrupted"] is True
    assert sorted(data["rejected"]) == ["P1", "P3"]
    assert data["rejected"]["P1"]["reason"] == "odd number"


def run_in_a_child(job: Any, cfg: Path) -> int:
    """The job run by a process of its own (with the fake tools); returns its exit code."""
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from nightlab import storage\n"
        "from nightlab.config import load_config\n"
        "from nightlab.engine import run\n"
        "from nightlab.job import Job\n"
        "from tests.fakes import make_registry\n"
        "from tests.unit.test_report_groups import PrefixGroups\n"
        "storage.free_bytes = lambda path: 10**12\n"
        "run(Job(Path(sys.argv[1])), load_config(Path(sys.argv[2])), make_registry(PrefixGroups))\n"
    )
    repo = Path(__file__).parents[2]
    child = subprocess.run(
        [sys.executable, "-c", code, str(job.output), str(cfg)],
        cwd=repo,
        check=False,
        timeout=60,
    )
    return child.returncode


def test_a_killed_run_keeps_the_rejection_reasons_and_the_earlier_data(tmp_path: Path) -> None:
    job, inp, cfg = four(tmp_path, cull="reject_odd", develop="noted")
    do_run(job, cfg)
    before = read_report(job)
    for name in ("P5.JPG", "P6.JPG"):
        (inp / name).write_bytes(name.encode())
        os.symlink(inp / name, folder(job, "import") / name)

    # dies in the step after the judge that rejects P5
    write_config(cfg, cull="reject_odd", develop="killer")
    assert run_in_a_child(job, cfg) == -signal.SIGKILL
    write_config(cfg, cull="reject_odd", develop="noted")
    do_run(job, cfg)

    after = read_report(job)
    entry = after["rejected"]["P5"]
    assert (entry["step"], entry["tool"], entry["reason"]) == ("cull", "reject_odd", "odd number")
    assert entry["scores"] == {"odd": 1.0} and entry["since"]
    assert after["rejected"]["P1"] == before["rejected"]["P1"]
    assert after["rejected"]["P3"] == before["rejected"]["P3"]
    for key in ("scores", "applied"):
        assert after["last_run"][key]["P2"] == before["last_run"][key]["P2"]
    kept_hints = [h for h in before["last_run"]["hints"] if h["photo"] == "P2"]
    assert kept_hints
    assert [h for h in after["last_run"]["hints"] if h["photo"] == "P2"] == kept_hints


def test_a_killed_run_keeps_the_groups(tmp_path: Path) -> None:
    job, inp, cfg = make(tmp_path, ["A1.JPG", "A2.JPG"])
    first = go(job, cfg)["groups"]
    for name in ("C1.JPG", "C2.JPG"):
        (inp / name).write_bytes(name.encode())
        os.symlink(inp / name, folder(job, "import") / name)

    # dies in the step after the judge that groups C1 and C2
    write_config(cfg, cull="prefix_groups", develop="killer")
    assert run_in_a_child(job, cfg) == -signal.SIGKILL
    write_config(cfg, cull="prefix_groups")
    after = go(job, cfg)["groups"]

    assert after["series:A1"] == first["series:A1"]  # from the report before the killed run
    assert after["series:C1"]["members"] == ["C1", "C2"]  # judged by the killed run


def record_writes(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The content of `report.json` after every write of it from now on."""
    writes: list[dict[str, Any]] = []
    write = RunReport.write_json

    def recording(self: RunReport, path: Path) -> None:
        write(self, path)
        writes.append(json.loads(path.read_text()))

    monkeypatch.setattr(RunReport, "write_json", recording)
    return writes


def test_a_checkpoint_is_marked_interrupted_and_the_finished_run_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _, cfg = four(tmp_path, cull="reject_odd")
    writes = record_writes(monkeypatch)
    report = do_run(job, cfg)
    assert [w["last_run"]["interrupted"] for w in writes] == [True, False]
    assert report.interrupted is False


def test_one_checkpoint_for_each_judge_that_rejects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # reject_odd rejects P1 and P3, keep_first then rejects P4; score_spy rejects nothing
    job, _, cfg = four(tmp_path, cull='["reject_odd", "keep_first"]', develop="score_spy")
    writes = record_writes(monkeypatch)
    do_run(job, cfg, dry_run=True)
    assert writes == []
    do_run(job, cfg)
    assert [sorted(w["rejected"]) for w in writes] == [
        ["P1", "P3"],
        ["P1", "P3", "P4"],
        ["P1", "P3", "P4"],  # the end of the run
    ]


@pytest.mark.parametrize(
    "error", [OSError(errno.ENOSPC, "No space left on device"), RecursionError("too deep")]
)
def test_a_failing_checkpoint_is_one_warning_and_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    job, _, cfg = four(tmp_path, cull="reject_odd")
    write = RunReport.write_json

    def failing(self: RunReport, path: Path) -> None:
        if self.interrupted:  # the checkpoint only
            raise error
        write(self, path)

    monkeypatch.setattr(RunReport, "write_json", failing)
    report = do_run(job, cfg)
    assert report.ok and delivered(job) == ["P2.JPG", "P4.JPG"]
    warnings = read_report(job)["last_run"]["warnings"]
    assert len(warnings) == 1
    assert "checkpoint" in warnings[0] and str(error) in warnings[0]


def test_a_checkpoint_does_not_change_what_the_rest_of_the_step_sees(tmp_path: Path) -> None:
    job, _, cfg = four(tmp_path)
    write_config(cfg, develop='["raw_appears", "recorder"]')

    class RawAppears(RejectOdd):
        """The user adds a RAW of P2 while the step runs."""

        name = "raw_appears"

        def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
            if photo.stem == "P2":
                (folder(job, "import") / "P2.ARW").write_bytes(b"late")
            return super().judge(photo, ctx)

    run(job, load_config(cfg), make_registry(RawAppears))
    seen = {c.photo_id: [p.name for p in c.source_files] for c in Recorder.calls}
    # the sources as the step began: the file in 01_import and the one in 02_cull, no P2.ARW
    assert seen == {"P2": ["P2.JPG", "P2.JPG"], "P4": ["P4.JPG", "P4.JPG"]}


def test_dry_run_reports_without_writing(tmp_path: Path) -> None:
    job, _, cfg = four(tmp_path, cull="reject_odd")
    do_run(job, cfg)
    before = job.report_path.read_text()
    report = do_run(job, cfg, dry_run=True)
    assert job.report_path.read_text() == before
    assert sorted(report.rejected) == ["P1", "P3"]


# --------------------------------------------------------------- config tables
def test_hints_table_parsing() -> None:
    base = {"steps": {"import": "link"}}
    default = parse_config(base)
    assert default.hints_enabled is True and default.hint_steps is None
    cfg = parse_config({**base, "hints": {"enabled": False, "steps": ["cull", "local"]}})
    assert cfg.hints_enabled is False and cfg.hint_steps == ("cull", "local")
    errors = parse_config(
        {**base, "hints": {"enabled": "no", "steps": ["nope"], "extra": 1}}
    ).parse_errors
    assert any("enabled" in e for e in errors)
    assert any("'nope'" in e for e in errors)
    assert any("unknown key 'extra'" in e for e in errors)
    assert any("must be a table" in e for e in parse_config({**base, "hints": []}).parse_errors)
    assert any("list" in e for e in parse_config({**base, "hints": {"steps": "cull"}}).parse_errors)


# ----------------------------------------------------------------------- console
def entries(count: int) -> RunReport:
    report = RunReport(steps=[StepStats("cull", "blur,series", done=3, new=1, rejected=count)])
    for number in range(count):
        report.new_rejections.append(
            RejectedEntry(f"P{number:02d}", "cull", "blur", f"blurry {number}", {}, "2026-01-01")
        )
    report.rejected = {e.photo: e for e in report.new_rejections}
    return report


def test_render_lists_rejected_and_total() -> None:
    text = entries(3).render()
    assert "rejected this run (3):" in text
    assert re.search(r"P00\s+cull/blur\s+blurry 0", text)
    assert "rejected in total: 3" in text and "report.json" in text and "_rejected/" in text
    assert "hints" not in text


def test_render_limits_lists_to_ten_lines() -> None:
    report = entries(13)
    text = report.render()
    assert text.count("blurry ") == 10
    assert "... 3 more in report.json" in text
    from nightlab.report import HintEntry

    report.hints = [HintEntry(f"P{i:02d}", "develop", "basic", f"note {i}") for i in range(12)]
    text = report.render(show_hints=True)
    assert "hints (12):" in text and text.count("note ") == 10 and "... 2 more" in text
    assert "hints" not in report.render(show_hints=False)


def test_render_without_rejections_has_only_the_table() -> None:
    text = RunReport(steps=[StepStats("cull", "none", done=0, new=0)]).render()
    assert "rejected this run" not in text and "rejected in total" not in text
    assert text.splitlines()[0].split()[4] == "rejected"


def test_render_total_counts_carried_rejections() -> None:
    report = entries(2)
    report.new_rejections.clear()
    text = report.render()
    assert "rejected this run" not in text and "rejected in total: 2" in text


def test_cli_prints_rejections_and_hints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(Registry, "from_entry_points", classmethod(lambda cls: make_registry()))
    inp = make_input(tmp_path / "in", ["P1.JPG", "P2.JPG"])
    cfg = write_config(tmp_path / "c.toml", cull="reject_odd")
    out = tmp_path / "out"
    assert main(["run", "-i", str(inp), "-o", str(out), "-c", str(cfg)]) == 0
    shown = capsys.readouterr().out
    assert "rejected this run (1):" in shown and "P1" in shown and "cull/reject_odd" in shown
    assert "hints (1):" in shown and "looks odd" in shown
    assert "rejected in total: 1" in shown
    # --no-hints: not printed, still stored
    shutil_rmtree(out)
    assert main(["run", "-i", str(inp), "-o", str(out), "-c", str(cfg), "--no-hints"]) == 0
    shown = capsys.readouterr().out
    assert "hints" not in shown and "rejected this run (1):" in shown
    stored = json.loads((out / ".nightlab" / "report.json").read_text())
    assert stored["last_run"]["hints"][0]["text"] == "looks odd"
    assert delivered_names(out) == ["P2.JPG"]


def shutil_rmtree(path: Path) -> None:
    import shutil

    shutil.rmtree(path)


def delivered_names(out: Path) -> list[str]:
    return sorted(p.name for p in out.iterdir() if not p.name.startswith("."))


def test_interrupt_with_failing_sync_keeps_the_previous_rejected_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nightlab import engine
    from nightlab.config import load_config
    from tests.fakes import Interrupter

    job, inp, cfg = four(tmp_path, cull="reject_odd")
    do_run(job, cfg)
    before = read_report(job)["rejected"]
    assert sorted(before) == ["P1", "P3"]
    (inp / "P6.JPG").write_bytes(b"six")  # new work for the interrupted run
    os.symlink(inp / "P6.JPG", folder(job, "import") / "P6.JPG")

    class SabotagingInterrupter(Interrupter):
        name = "sabotage"

        def run(self, input_path: Path, out_dir: Path, ctx: Any) -> Path:
            def broken(self: Any) -> None:
                raise OSError("disk went away")

            monkeypatch.setattr(engine._Engine, "_rescan", broken)
            return super().run(input_path, out_dir, ctx)

    write_config(cfg, cull="reject_odd", local="sabotage")
    registry = make_registry(SabotagingInterrupter)
    with pytest.raises(KeyboardInterrupt):
        engine.run(job, load_config(cfg), registry)
    data = read_report(job)
    assert data["last_run"]["interrupted"] is True
    assert data["rejected"] == before


def test_import_row_shows_a_dash_for_rejected(tmp_path: Path) -> None:
    job, _, cfg = four(tmp_path, cull="reject_odd")
    table = do_run(job, cfg).render_table().splitlines()
    assert table[1].split()[:2] == ["import", "link"]
    assert table[1].split()[4] == "-"
    assert table[2].split()[4] == "2"
    dry = do_run(job, cfg, dry_run=True).render_table().splitlines()
    assert dry[1].split()[4] == "-"


def test_dry_run_does_not_warn_about_an_unreadable_report(tmp_path: Path) -> None:
    job, _, cfg = four(tmp_path, cull="reject_odd")
    do_run(job, cfg)
    job.report_path.write_text("{ broken")
    assert do_run(job, cfg, dry_run=True).warnings == []
    assert any("report.json" in w for w in do_run(job, cfg).warnings)


def test_clean_check_does_not_print_report_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(Registry, "from_entry_points", classmethod(lambda cls: make_registry()))
    inp = make_input(tmp_path / "in", ["P2.JPG"])
    cfg = write_config(tmp_path / "c.toml", cull="reject_odd")
    out = tmp_path / "out"
    assert main(["run", "-i", str(inp), "-o", str(out), "-c", str(cfg)]) == 0
    (out / ".nightlab" / "report.json").write_text("{ broken")
    capsys.readouterr()
    assert main(["clean", "-o", str(out), "--yes"]) == 0
    assert "report.json" not in capsys.readouterr().err


def test_write_json_fsyncs_before_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    synced: list[tuple[int, int]] = []  # (inode, size) of the file at the moment of fsync
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd: int) -> None:
        events.append("fsync")
        info = os.fstat(fd)
        synced.append((info.st_ino, info.st_size))
        real_fsync(fd)

    def replace(src: Any, dst: Any) -> None:
        events.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    path = tmp_path / "report.json"
    RunReport().write_json(path)
    assert events == ["fsync", "replace"]
    final = path.stat()
    assert final.st_size > 0
    assert synced == [(final.st_ino, final.st_size)]  # the finished file itself was synced
    assert "last_run" in json.loads(path.read_text())


# --------------------------------------------------------------- resumed runs
def put_back(job: Any, stem: str) -> None:
    """Make the next run process `stem` again from the develop step."""
    os.replace(folder(job, "develop") / f"{stem}.JPG", folder(job, "cull") / f"{stem}.JPG")
    for step in ("local", "style", "retouch", "crop", "export"):
        (folder(job, step) / f"{stem}.JPG").unlink(missing_ok=True)
    (job.output / f"{stem}.JPG").unlink()


def noted_round(monkeypatch: pytest.MonkeyPatch, number: int, quiet: bool = False) -> None:
    monkeypatch.setattr(Noted, "round", number)
    monkeypatch.setattr(Noted, "quiet", quiet)


def test_a_resumed_run_keeps_the_data_of_the_photos_it_did_not_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _, cfg = four(tmp_path, develop="noted")
    noted_round(monkeypatch, 1)
    do_run(job, cfg)
    put_back(job, "P2")
    noted_round(monkeypatch, 2)
    do_run(job, cfg)
    last = read_report(job)["last_run"]
    for stem in ("P1", "P3", "P4"):
        assert last["applied"][stem] == {"develop": {"noted": {"round": 1}}}
        assert last["scores"][stem] == {"quality": 1.0}
        assert [h["text"] for h in last["hints"] if h["photo"] == stem] == [
            f"noted hint of run 1 for {stem}"
        ]
    assert last["applied"]["P2"] == {"develop": {"noted": {"round": 2}}}
    assert last["scores"]["P2"] == {"quality": 2.0}


def test_a_reprocessed_photo_loses_the_hints_and_applied_data_the_new_run_does_not_repeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new result replaces the old one completely, even when the new one is empty (#25)."""
    job, _, cfg = four(tmp_path, develop="noted")
    noted_round(monkeypatch, 1)
    do_run(job, cfg)
    put_back(job, "P2")
    noted_round(monkeypatch, 2, quiet=True)
    do_run(job, cfg)
    last = read_report(job)["last_run"]
    assert "P2" not in last["applied"]
    assert [h for h in last["hints"] if h["photo"] == "P2"] == []
    assert last["applied"]["P3"] == {"develop": {"noted": {"round": 1}}}
    assert len([h for h in last["hints"] if h["photo"] == "P3"]) == 1


def test_a_reprocessed_photo_loses_the_scores_the_new_run_does_not_repeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _, cfg = four(tmp_path, cull="reject_odd", develop="noted")
    noted_round(monkeypatch, 1)
    do_run(job, cfg)
    put_back(job, "P2")
    noted_round(monkeypatch, 2, quiet=True)
    do_run(job, cfg)
    last = read_report(job)["last_run"]
    # the cull step did not run again for P2, so its score stays; the develop step's goes
    assert last["scores"]["P2"] == {"odd": 0.0}
    assert last["scores"]["P4"] == {"odd": 0.0, "quality": 1.0}


def test_a_run_with_nothing_to_do_keeps_all_the_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _, cfg = four(tmp_path, cull="reject_odd", develop="noted")
    noted_round(monkeypatch, 1)
    do_run(job, cfg)
    first = read_report(job)["last_run"]
    do_run(job, cfg)
    last = read_report(job)["last_run"]
    for key in ("applied", "scores", "score_steps", "hints"):
        assert last[key] == first[key]


def test_an_interrupted_resumed_run_keeps_the_data_of_the_other_photos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _, cfg = four(tmp_path, develop="noted")
    noted_round(monkeypatch, 1)
    do_run(job, cfg)
    put_back(job, "P2")
    interrupting = write_config(tmp_path / "interrupting.toml", develop="interrupter")
    with pytest.raises(KeyboardInterrupt):
        do_run(job, interrupting)
    last = read_report(job)["last_run"]
    assert last["interrupted"] is True
    assert sorted(last["applied"]) == ["P1", "P3", "P4"]
    assert last["scores"]["P3"] == {"quality": 1.0}
    assert len([h for h in last["hints"] if h["photo"] == "P3"]) == 1


def test_the_deliver_step_replaces_its_data_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _, cfg = four(tmp_path, develop="noted", deliver="noted")
    noted_round(monkeypatch, 1)
    do_run(job, cfg)
    (job.output / "P2.JPG").unlink()  # only the delivery of P2 is done again
    noted_round(monkeypatch, 2, quiet=True)
    do_run(job, cfg)
    last = read_report(job)["last_run"]
    assert last["applied"]["P2"] == {"develop": {"noted": {"round": 1}}}
    assert sorted(last["applied"]["P3"]) == ["deliver", "develop"]
    assert sorted(h["step"] for h in last["hints"] if h["photo"] == "P2") == ["develop"]


def test_scores_of_an_unknown_step_are_dropped_when_the_photo_is_processed_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A report of 0.6.0 and older has no `score_steps`."""
    job, _, cfg = four(tmp_path, develop="noted")
    noted_round(monkeypatch, 1)
    do_run(job, cfg)
    data = read_report(job)
    del data["last_run"]["score_steps"]
    job.report_path.write_text(json.dumps(data))
    put_back(job, "P2")
    noted_round(monkeypatch, 2, quiet=True)
    do_run(job, cfg)
    last = read_report(job)["last_run"]
    assert "P2" not in last["scores"]
    assert last["scores"]["P3"] == {"quality": 1.0}


def previous_report_with(job: Any, **changes: Any) -> None:
    data = read_report(job)
    data["last_run"].update(changes)
    job.report_path.write_text(json.dumps(data))  # NaN is written as a bare NaN, as old runs did


MALFORMED = {
    "unhashable hint photo": {
        "hints": [{"photo": ["P1"], "step": ["develop"], "tool": "t", "text": "x"}]
    },
    "unhashable hint step": {"hints": [{"photo": "P1", "step": ["x"], "tool": "t", "text": "x"}]},
    "huge score": {"scores": {"P1": {"a": 10**400}}},
    "nan score": {"scores": {"P1": {"a": float("nan")}}},
    "nan in applied": {"applied": {"P3": {"develop": {"noted": {"a": float("nan")}}}}},
    "applied of the wrong type": {"applied": {"P1": ["x"], "P2": {"develop": 3}}},
    "scores of the wrong type": {"scores": {"P1": {"a": "text", "b": True}, "P2": 7}},
    "score steps of the wrong type": {"score_steps": {"P1": {"c": ["develop"]}, "P2": "x"}},
    "hints of the wrong type": {"hints": ["x", {"photo": "P1"}]},
}


@pytest.mark.parametrize("changes", MALFORMED.values(), ids=MALFORMED.keys())
def test_malformed_data_in_the_previous_report_is_dropped_with_a_warning(
    tmp_path: Path, changes: dict[str, Any]
) -> None:
    job, _, cfg = four(tmp_path, develop="noted")
    do_run(job, cfg)
    previous_report_with(job, **changes)
    report = do_run(job, cfg)
    data = read_report(job)  # the run completed and wrote a valid report
    assert report.ok
    assert any("previous report.json" in w for w in report.warnings)
    json.dumps(data, allow_nan=False)


def test_the_valid_data_next_to_malformed_data_is_kept(tmp_path: Path) -> None:
    job, _, cfg = four(tmp_path, develop="noted")
    do_run(job, cfg)
    previous_report_with(
        job,
        applied={"P1": ["x"], "P3": {"develop": {"noted": {"a": 1}}}},
        scores={"P1": {"a": "text", "b": True, "c": 2}, "P2": 7},
        hints=["x", {"photo": "P1", "step": "develop", "tool": "t", "text": "ok"}],
    )
    do_run(job, cfg)
    last = read_report(job)["last_run"]
    assert last["applied"] == {"P3": {"develop": {"noted": {"a": 1}}}}
    assert last["scores"] == {"P1": {"c": 2.0}}
    assert last["hints"] == [{"photo": "P1", "step": "develop", "tool": "t", "text": "ok"}]


def test_a_photo_passed_through_by_a_none_step_loses_the_data_of_that_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _, cfg = four(tmp_path, cull="reject_odd", develop="noted")
    noted_round(monkeypatch, 1)
    do_run(job, cfg)
    put_back(job, "P2")
    do_run(job, write_config(tmp_path / "none.toml", cull="reject_odd", develop="none"))
    last = read_report(job)["last_run"]
    assert "P2" not in last["applied"]
    assert [h["step"] for h in last["hints"] if h["photo"] == "P2"] == []
    assert last["scores"]["P2"] == {"odd": 0.0}  # the cull step did not run again
    assert last["applied"]["P4"] == {"develop": {"noted": {"round": 1}}}
    assert last["scores"]["P4"] == {"odd": 0.0, "quality": 1.0}
    assert [h["step"] for h in last["hints"] if h["photo"] == "P4"] == ["develop"]


def test_a_dry_run_over_a_none_step_keeps_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _, cfg = four(tmp_path, develop="noted")
    noted_round(monkeypatch, 1)
    do_run(job, cfg)
    put_back(job, "P2")
    before = job.report_path.read_bytes()
    do_run(job, write_config(tmp_path / "none.toml", develop="none"), dry_run=True)
    assert job.report_path.read_bytes() == before

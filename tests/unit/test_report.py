"""Report schema, rejected-state synchronisation, hints and the console summary."""

import json
import os
import re
from pathlib import Path
from typing import Any

import pytest

from nightlab.cli import main
from nightlab.config import parse_config
from nightlab.registry import Registry
from nightlab.report import HintEntry, RejectedEntry, RunReport, StepStats
from tests.fakes import make_registry
from tests.helpers import make_input, write_config
from tests.unit.test_engine import do_run, folder, make_job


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


def test_a_resumed_run_keeps_the_data_of_the_earlier_runs(tmp_path: Path) -> None:
    """A run that processes one photo again must not lose the data of the others (#11)."""
    job, _, cfg = four(tmp_path, develop="scorer")
    do_run(job, cfg)
    first = read_report(job)["last_run"]
    assert sorted(first["applied"]) == ["P1", "P2", "P3", "P4"]
    # the user wants one photo again: the delivered copy is removed, so it is processed again
    (job.output / "P2.JPG").unlink()
    do_run(job, cfg)
    last = read_report(job)["last_run"]
    assert sorted(last["applied"]) == ["P1", "P2", "P3", "P4"]
    assert last["applied"]["P3"]["develop"]["scorer"] == {"quality": 0.5}
    assert last["scores"]["P3"] == {"quality": 0.5}
    assert any(hint["photo"] == "P3" for hint in last["hints"])
    # the photo that ran again has the fresh data
    assert last["applied"]["P2"]["develop"]["scorer"] == {"quality": 0.5}
    assert sum(1 for hint in last["hints"] if hint["photo"] == "P2") == 1


def put_back(job: Any, stem: str) -> None:
    """Put a photo back into the cull folder, so that the tools run again for it."""
    moved = False
    for step in ("develop", "local", "style", "retouch", "crop", "export"):
        source = folder(job, step) / f"{stem}.JPG"
        if source.exists():
            if step == "develop":
                os.replace(source, folder(job, "cull") / f"{stem}.JPG")
                moved = True
            else:
                source.unlink()
    assert moved, "the photo was not in the step folders"
    (job.output / f"{stem}.JPG").unlink(missing_ok=True)


def test_a_resumed_run_replaces_the_outdated_hints(tmp_path: Path) -> None:
    """A tool that runs again replaces the older hints of the same photo and step."""
    job, _, cfg = four(tmp_path, develop="scorer")
    do_run(job, cfg)
    put_back(job, "P2")
    do_run(job, cfg)
    last = read_report(job)["last_run"]
    hints = [hint for hint in last["hints"] if hint["photo"] == "P2"]
    assert len(hints) == 1, "the outdated hint of the earlier run is still in the report"
    assert hints[0]["text"] == "scorer hint for P2"
    # the photos this run did not touch keep their hints
    assert sum(1 for hint in last["hints"] if hint["photo"] == "P3") == 1


def test_a_resumed_run_replaces_the_outdated_applied_data(tmp_path: Path) -> None:
    """The data of a tool that ran again replaces the older one (it is not merged with it)."""
    report = RunReport()
    report.carry_over(
        {
            "applied": {"P1": {"develop": {"tool": {"temperature": -0.2, "tint": 0.3}}}},
            "scores": {"P1": {"sharpness": 10.0, "blur": 0.9}},
            "hints": [{"photo": "P1", "step": "develop", "tool": "tool", "text": "old"}],
        }
    )
    report.add_applied("P1", "develop", "tool", {"temperature": 0.1})
    report.scores.setdefault("P1", {}).update({"sharpness": 20.0})
    report.hints.append(HintEntry("P1", "develop", "tool", "new"))
    last = report.to_dict()["last_run"]
    assert last["applied"] == {"P1": {"develop": {"tool": {"temperature": 0.1}}}}
    assert last["scores"] == {"P1": {"sharpness": 20.0, "blur": 0.9}}
    assert [hint["text"] for hint in last["hints"]] == ["new"]


def test_the_data_of_the_photos_that_did_not_run_is_kept(tmp_path: Path) -> None:
    """The data of a photo this run did not touch stays in the report."""
    job, _, cfg = four(tmp_path, develop="scorer")
    do_run(job, cfg)
    put_back(job, "P2")
    do_run(job, cfg)
    last = read_report(job)["last_run"]
    assert last["applied"]["P3"] == {"develop": {"scorer": {"quality": 0.5}}}
    assert last["scores"]["P3"] == {"quality": 0.5}
    assert any(hint["photo"] == "P3" for hint in last["hints"])


def test_an_unreadable_previous_report_does_not_stop_the_run(tmp_path: Path) -> None:
    """The data of the earlier runs is lost, but the run goes on (#11)."""
    job, _, cfg = four(tmp_path, develop="scorer")
    do_run(job, cfg)
    job.report_path.write_text("{ this is not json")
    report = do_run(job, cfg)
    assert report.ok
    assert any("report.json" in warning for warning in report.warnings)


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

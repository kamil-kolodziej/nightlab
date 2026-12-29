"""Acceptance harness: checks the pipeline against a test set of real photos.

The test set is a folder with `testset-manifest.toml` and `input/` (all photos, flat);
`build_testset.py` builds the shipped one from the manifest beside this module, or bring your
own. Photos are never part of the repository. Each `[[photo]]` entry has an `id` (the file name
stem in `input/`) and may carry these machine-checkable fields; entries without them are ignored:

- `keep` (bool): the cull outcome; `false` = a judge must reject the photo.
- `reject_tool` (str): with `keep = false`, the judge that must reject it first (`blur`,
  `exposure`, `eyes`, `duplicates`, or a VLM judge, which is only checked on a run report).
- `level_deg` (float): the rotation the `level` tool should apply, in degrees, counter-clockwise
  positive; `0` = it should leave the photo alone. `level_tol` (float, default 0.5): tolerance.
- `known_issue` (int): issue number; the failing check named by `known_issue_check` is then an
  expected failure. `known_issue_check` (`"cull"`, `"level"` or `"report"`; needs `known_issue`):
  default `"level"` when `level_deg` is present, else `"cull"`; only that check is an expected
  failure (`"cull"` also covers the report check of the same photo).
- `input` (bool, default true): `false` for entries without a photo in `input/`.

The tool level runs the built-in non-VLM judges and the `level` estimate on the same
previews and inputs the pipeline gives them (for `level`: after `develop/basic` for a RAW and
after `local/clahe`), with the options of the default pipeline.
"""

import importlib.util
import tempfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nightlab import config, models, registry
from nightlab.kinds import kind_of
from nightlab.photos import Photo, scan_folder
from nightlab.tools import crop_level
from nightlab.tools.base import GroupJudge, JudgeInput, SingleJudge, ToolContext, Verdict
from nightlab.tools.develop_basic import BasicDevelop
from nightlab.tools.imageio import read_image
from nightlab.tools.judge_blur import BlurJudge
from nightlab.tools.judge_duplicates import DuplicatesJudge
from nightlab.tools.judge_exposure import ExposureJudge
from nightlab.tools.judge_eyes import EyesJudge
from nightlab.tools.judge_series import SeriesJudge
from nightlab.tools.local_clahe import ClaheTool

MANIFEST = "testset-manifest.toml"
#: Judges that run even if no manifest entry names them: the one every pipeline has. `series` is
#: not a default: no pipeline runs it before `duplicates`, and it only runs if an entry names it.
DEFAULT_JUDGES = ("blur",)
CHECKS = ("cull", "level", "report")
DEFAULT_LEVEL_TOL = 0.5
#: The non-VLM cull judges, in pipeline order (a photo rejected by one is not seen by the next).
JUDGES: dict[str, SingleJudge | GroupJudge] = {
    "blur": BlurJudge(),
    "exposure": ExposureJudge(),
    "eyes": EyesJudge(),
    "duplicates": DuplicatesJudge(),
    "series": SeriesJudge(),
}


@dataclass(frozen=True)
class Expectation:
    id: str
    keep: bool | None = None
    reject_tool: str | None = None
    level_deg: float | None = None
    level_tol: float = DEFAULT_LEVEL_TOL
    known_issue: int | None = None
    known_issue_check: str | None = None
    has_input: bool = True


@dataclass
class Outcome:
    """What the judges did with one photo."""

    rejected_by: str | None = None
    reason: str = ""
    scores: dict[str, float] = field(default_factory=dict)


def load_expectations(root: Path) -> list[Expectation]:
    """The entries of the manifest that carry structured fields (ValueError if malformed)."""
    cull_judges = set(registry.Registry.from_entry_points().available("cull"))
    data = tomllib.loads((root / MANIFEST).read_text(encoding="utf-8"))
    result = []
    for entry in data.get("photo", []):
        if not {"keep", "reject_tool", "level_deg"} & entry.keys():
            continue
        pid = entry["id"]
        keep, tool = entry.get("keep"), entry.get("reject_tool")
        deg, tol = entry.get("level_deg"), entry.get("level_tol", DEFAULT_LEVEL_TOL)
        issue = entry.get("known_issue")
        if keep is not None and not isinstance(keep, bool):
            raise ValueError(f"{pid}: keep must be true or false")
        if tool is not None and (not isinstance(tool, str) or keep is not False):
            raise ValueError(f"{pid}: reject_tool is a name and needs keep = false")
        for name, value in (("level_deg", deg), ("level_tol", tol)):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int | float)
            ):
                raise ValueError(f"{pid}: {name} must be a number")
        if issue is not None and (isinstance(issue, bool) or not isinstance(issue, int)):
            raise ValueError(f"{pid}: known_issue must be an issue number")
        if tool is not None and tool not in cull_judges:
            raise ValueError(f"{pid}: reject_tool {tool!r} is not a cull judge")
        check = entry.get("known_issue_check", "level" if deg is not None else "cull")
        if issue is None and "known_issue_check" in entry:
            raise ValueError(f"{pid}: known_issue_check needs known_issue")
        if check not in CHECKS:
            raise ValueError(f"{pid}: known_issue_check must be one of {', '.join(CHECKS)}")
        result.append(
            Expectation(
                pid,
                keep,
                tool,
                None if deg is None else float(deg),
                float(tol),
                issue,
                check,
                bool(entry.get("input", True)),
            )
        )
    return result


def clear_caches() -> None:
    """Forget process-wide caches (models, faces, onnx sessions, lens database), so what an
    earlier test faked or loaded does not reach the real photos."""
    from nightlab import faces, onnx_runtime
    from nightlab.tools import lens

    models._VERIFIED.clear()
    onnx_runtime.clear_sessions()
    faces.clear_cache()
    lens.clear_database()


def default_options(tool: str) -> dict[str, Any]:
    """The options the default pipeline gives `tool` (empty if it sets none)."""
    cfg = config.load_config(config.default_config_path())
    options: dict[str, Any] = dict(cfg.options.get(tool, {}))
    return options


def judge_input(photo: Photo, scores: Mapping[str, float] | None = None) -> JudgeInput:
    return JudgeInput(
        stem=photo.stem,
        working_file=photo.working_file,
        kind=photo.kind,
        source_files=tuple(photo.files.values()),
        scores=dict(scores or {}),
    )


def usable_judges(expectations: list[Expectation]) -> list[str]:
    """Judges to run: `blur` and every judge a manifest entry names (`series` only if named),
    in pipeline order; `eyes` only if onnxruntime and its models are there."""
    wanted = set(DEFAULT_JUDGES) | {e.reject_tool for e in expectations if e.reject_tool}
    return [name for name in JUDGES if name in wanted and _available(name)]


def _available(name: str) -> bool:
    if name != "eyes":
        return True
    if importlib.util.find_spec("onnxruntime") is None:
        return False
    catalogue = models.load_catalogue()
    return all(m in catalogue and models.is_cached(catalogue[m]) for m in EyesJudge.requires_models)


def run_judges(photos: Mapping[str, Photo], names: list[str]) -> dict[str, Outcome]:
    """Run the judges over all photos like the cull step: in order, rejected photos drop out."""
    outcomes = {stem: Outcome() for stem in photos}
    for name in names:
        judge = JUDGES[name]
        ctx = ToolContext(photo_id="", options=default_options(name), step="cull")
        alive = [p for p in photos.values() if outcomes[p.stem].rejected_by is None]
        inputs = [judge_input(p, outcomes[p.stem].scores) for p in alive]
        verdicts: dict[str, Verdict] = {}
        if isinstance(judge, GroupJudge) and judge.group:
            try:
                verdicts = dict(judge.judge_group(inputs, ctx))
            except Exception as exc:  # the pipeline fails the group's photos the same way
                for item in inputs:
                    _fail(outcomes[item.stem], name, exc)
        else:
            assert isinstance(judge, SingleJudge)
            for item in inputs:
                try:
                    verdicts[item.stem] = judge.judge(item, _context(ctx, item))
                except Exception as exc:  # one broken photo drops out, the others go on
                    _fail(outcomes[item.stem], name, exc)
        for stem, verdict in verdicts.items():
            out = outcomes[stem]
            out.scores.update(verdict.scores)
            if not verdict.keep:
                out.rejected_by, out.reason = name, verdict.reason
    return outcomes


def _fail(outcome: Outcome, name: str, exc: Exception) -> None:
    outcome.rejected_by, outcome.reason = "error", f"{name} failed: {exc}"


def _context(ctx: ToolContext, item: JudgeInput) -> ToolContext:
    return ToolContext(photo_id=item.stem, options=ctx.options, input_kind=item.kind, step="cull")


def _numbers(scores: Mapping[str, float]) -> str:
    return ", ".join(f"{k}={v:.3g}" for k, v in scores.items()) or "no scores"


def cull_problem(exp: Expectation, outcome: Outcome) -> str | None:
    """One line describing a mismatch with `keep` / `reject_tool`, or None."""
    if exp.keep is None:
        return None
    if outcome.rejected_by == "error":
        return f"{exp.id}: a judge failed ({outcome.reason}), not a verdict"
    if exp.keep:
        if outcome.rejected_by is None:
            return None
        return (
            f"{exp.id}: expected kept, got rejected by {outcome.rejected_by} "
            f"({outcome.reason}) [{_numbers(outcome.scores)}]"
        )
    wanted = exp.reject_tool or "any judge"
    if outcome.rejected_by is None:
        return f"{exp.id}: expected rejected by {wanted}, got kept [{_numbers(outcome.scores)}]"
    if exp.reject_tool and outcome.rejected_by != exp.reject_tool:
        return (
            f"{exp.id}: expected rejected by {wanted}, got rejected by "
            f"{outcome.rejected_by} ({outcome.reason}) [{_numbers(outcome.scores)}]"
        )
    return None


def level_input(photo: Photo, work_dir: Path) -> Path:
    """The file the `level` tool would receive in the default pipeline: the photo itself (a
    TIFF or JPEG) or, for a RAW, the output of `develop/basic`; then `local/clahe`."""
    path = photo.working_file
    sources = list(photo.files.values())
    if photo.kind == "raw":
        ctx = ToolContext(
            photo_id=photo.stem,
            options=default_options("basic"),
            input_kind="raw",
            source_files=sources,
            step="develop",
        )
        path = BasicDevelop().run(path, Path(tempfile.mkdtemp(dir=work_dir)), ctx)
    ctx = ToolContext(
        photo_id=photo.stem,
        options=default_options("clahe"),
        input_kind=kind_of(path) or "",
        source_files=sources,
        step="local",
    )
    return ClaheTool().run(path, Path(tempfile.mkdtemp(dir=work_dir)), ctx)


def level_angle(path: Path) -> tuple[float, float | None]:
    """(rotation the `level` tool would apply in degrees, confidence or None), 0 if it leaves
    the photo alone (no horizon, low confidence or a negligible tilt)."""
    options = default_options("level")
    max_angle = float(options.get("max_angle", crop_level.DEFAULT_MAX_ANGLE))
    min_confidence = float(options.get("min_confidence", crop_level.DEFAULT_MIN_CONFIDENCE))
    found = crop_level.estimate_tilt(read_image(path), max_angle)
    if found is None:
        return 0.0, None
    angle, confidence = found
    if confidence < min_confidence or abs(angle) < crop_level.MIN_CORRECTION:
        return 0.0, confidence
    return angle, confidence


def level_problem(exp: Expectation, angle: float, confidence: float | None) -> str | None:
    if exp.level_deg is None or abs(angle - exp.level_deg) <= exp.level_tol:
        return None
    seen = "no horizon" if confidence is None else f"confidence {confidence:.2f}"
    return (
        f"{exp.id}: expected level {exp.level_deg:+.1f} deg (tol {exp.level_tol:g}), "
        f"got {angle:+.1f} deg ({seen})"
    )


def report_name(names: set[str], pid: str) -> str | None:
    """The report's name for a photo: equal to the id or ending with `-<id>` (date prefix)."""
    for name in sorted(names):
        if name == pid or name.endswith("-" + pid):
            return name
    return None


def report_problem(exp: Expectation, report: Mapping[str, Any]) -> str | None:
    """One line describing a mismatch between `keep` / `reject_tool` and a run's report.json."""
    if exp.keep is None:
        return None
    last = report["last_run"]
    rejected: Mapping[str, Any] = report.get("rejected", {})
    names = set(rejected) | set(last.get("applied", {})) | set(last.get("scores", {}))
    names |= {str(e.get("photo", "")) for e in last.get("errors", [])}
    names |= {str(h.get("photo", "")) for h in last.get("hints", [])}
    name = report_name(names, exp.id)
    if name is None:
        return f"{exp.id}: not in the report"
    entry = rejected.get(name)
    if exp.keep:
        if entry is None:
            return None
        return (
            f"{exp.id}: expected kept, report has it rejected by {entry['step']}/{entry['tool']} "
            f"({entry['reason']})"
        )
    wanted = exp.reject_tool or "any judge"
    if entry is None:
        return f"{exp.id}: expected rejected by {wanted}, report has it kept"
    if exp.reject_tool and entry["tool"] != exp.reject_tool:
        return (
            f"{exp.id}: expected rejected by {wanted}, report has {entry['tool']} "
            f"({entry['reason']})"
        )
    return None


def input_photos(root: Path) -> dict[str, Photo]:
    return scan_folder(root / "input")

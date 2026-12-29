"""Acceptance test on a set of real photos, the shipped one or your own (see `harness.py`).

    NIGHTLAB_TESTSET=/path/to/set uv run pytest tests/acceptance
    NIGHTLAB_TESTSET_REPORT=/path/to/report.json   # also check a full run's report.json

Skipped without NIGHTLAB_TESTSET. The variables are read when this module is imported, because
the test suite clears `NIGHTLAB_*` for every unit test.
"""

import json
import os
from pathlib import Path
from typing import Any

import pytest

from tests.acceptance import harness
from tests.acceptance.harness import Expectation, Outcome

_ROOT = Path(os.environ["NIGHTLAB_TESTSET"]) if os.environ.get("NIGHTLAB_TESTSET") else None
_REPORT = os.environ.get("NIGHTLAB_TESTSET_REPORT")

_READY = _ROOT is not None and (_ROOT / harness.MANIFEST).is_file() and (_ROOT / "input").is_dir()

pytestmark = pytest.mark.skipif(
    not _READY,
    reason="NIGHTLAB_TESTSET does not point to a test set with testset-manifest.toml and input/",
)

EXPECTATIONS = [e for e in harness.load_expectations(_ROOT) if e.has_input] if _READY else []


#: `known_issue_check` values that make a check an expected failure (a cull problem shows in
#: the report of a full run too).
_COVERS = {"cull": ("cull",), "level": ("level",), "report": ("report", "cull")}


def _params(check: str, select: Any) -> list[Any]:
    result = []
    for exp in EXPECTATIONS:
        if not select(exp):
            continue
        marks = (
            [pytest.mark.xfail(reason=f"known issue #{exp.known_issue}", strict=False)]
            if exp.known_issue and exp.known_issue_check in _COVERS[check]
            else []
        )
        result.append(pytest.param(exp, id=exp.id, marks=marks))
    return result


@pytest.fixture(scope="module", autouse=True)
def _clean_caches() -> None:
    harness.clear_caches()  # module fixtures run before the per-test clearing of conftest


@pytest.fixture(scope="module")
def photos() -> dict[str, Any]:
    assert _ROOT is not None
    return harness.input_photos(_ROOT)


@pytest.fixture(scope="module")
def judges() -> list[str]:
    return harness.usable_judges(EXPECTATIONS)


@pytest.fixture(scope="module")
def outcomes(photos: dict[str, Any], judges: list[str]) -> dict[str, Outcome]:
    return harness.run_judges(photos, judges)


@pytest.mark.parametrize("exp", _params("cull", lambda e: e.keep is not None))
def test_cull(
    exp: Expectation, photos: dict[str, Any], judges: list[str], outcomes: dict[str, Outcome]
) -> None:
    if exp.reject_tool and exp.reject_tool not in judges:
        pytest.skip(f"{exp.reject_tool} is not run here (VLM judge or model missing)")
    assert exp.id in photos, f"{exp.id}: no such file in input/"
    problem = harness.cull_problem(exp, outcomes[exp.id])
    assert problem is None, problem


@pytest.mark.parametrize("exp", _params("level", lambda e: e.level_deg is not None))
def test_level(exp: Expectation, photos: dict[str, Any], tmp_path: Path) -> None:
    assert exp.id in photos, f"{exp.id}: no such file in input/"
    path = harness.level_input(photos[exp.id], tmp_path)
    angle, confidence = harness.level_angle(path)
    problem = harness.level_problem(exp, angle, confidence)
    assert problem is None, problem


@pytest.mark.skipif(not _REPORT, reason="NIGHTLAB_TESTSET_REPORT not set")
@pytest.mark.parametrize("exp", _params("report", lambda e: e.keep is not None))
def test_report(exp: Expectation) -> None:
    assert _REPORT is not None
    report = json.loads(Path(_REPORT).read_text(encoding="utf-8"))
    problem = harness.report_problem(exp, report)
    assert problem is None, problem

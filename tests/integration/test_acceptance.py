"""The acceptance test on the test set of the owner (optional).

Runs only when NIGHTLAB_TEST_SET points to a folder with photos (the test set of the
workstation). What nightlab should do with every photo is written in `expect.toml` next
to the photos, so that no name of a photo ever ends up in the repository:

    [[cases]]
    photo = "family-01"
    expect = "keep"          # or "reject", or "any" (not checked)

    [[cases]]
    photo = "blurry-01"
    expect = "reject"
    reason = "blur"          # a part of the reason (optional)

The whole default pipeline runs on the photos (they are only read, never copied into the
repository) and every expectation is checked.

`NIGHTLAB_TEST_CONFIG` names a pipeline file to use instead of the built-in one.
"""

import json
import os
import tomllib
from pathlib import Path
from typing import Any

import pytest

from nightlab.cli import main
from nightlab.photos import scan_folder

TEST_SET = os.environ.get("NIGHTLAB_TEST_SET")
EXPECT_ENV = "NIGHTLAB_TEST_EXPECT"
CONFIG_ENV = "NIGHTLAB_TEST_CONFIG"

pytestmark = pytest.mark.skipif(
    not TEST_SET or not Path(TEST_SET).is_dir(),
    reason="NIGHTLAB_TEST_SET not set (the test set of the workstation)",
)


def expectations(folder: Path) -> list[dict[str, Any]]:
    """The cases of the expectations file (an empty list when there is none)."""
    named = os.environ.get(EXPECT_ENV)
    path = Path(named) if named else folder / "expect.toml"
    if not path.is_file():
        return []
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    cases = data.get("cases")
    if not isinstance(cases, list):
        return []
    return [case for case in cases if isinstance(case, dict)]


def test_the_test_set_is_handled_as_expected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert TEST_SET is not None
    photos = scan_folder(Path(TEST_SET))
    assert photos, f"no photos in {TEST_SET}"
    cases = expectations(Path(TEST_SET))
    out = tmp_path / "out"

    command = ["run", "--input", str(TEST_SET), "--output", str(out)]
    config = os.environ.get(CONFIG_ENV)
    if config:
        command += ["--config", config]
    code = main(command)
    captured = capsys.readouterr()
    assert code == 0, captured.out + captured.err

    report = json.loads((out / ".nightlab" / "report.json").read_text(encoding="utf-8"))
    rejected = report["rejected"]
    errors = report["last_run"]["errors"]
    assert not errors, f"errors in the run: {errors}"

    print(f"\n{len(photos)} photo(s), {len(rejected)} rejected")
    for stem in sorted(photos):
        if stem in rejected:
            print(f"  {stem}: rejected - {rejected[stem]['reason']}")
        else:
            print(f"  {stem}: kept")

    for case in cases:
        stem = str(case.get("photo", ""))
        expect = str(case.get("expect", "any"))
        if not stem:
            continue
        assert stem in photos, f"{stem} is not in the test set"
        if expect == "keep":
            assert stem not in rejected, f"{stem} was rejected: {rejected[stem]['reason']}"
        elif expect == "reject":
            assert stem in rejected, f"{stem} was kept, but it should be rejected"
            reason = str(case.get("reason", ""))
            if reason:
                assert reason.lower() in rejected[stem]["reason"].lower(), (
                    f"{stem}: the reason {rejected[stem]['reason']!r} does not contain {reason!r}"
                )
        elif expect != "any":
            pytest.fail(f"{stem}: unknown expectation {expect!r}")

    # every kept photo is delivered
    for stem in photos:
        if stem in rejected:
            continue
        assert (out / f"{stem}.jpg").is_file(), f"{stem}: nothing was delivered"

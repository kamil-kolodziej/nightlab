"""The job's record of its input folder and of the input files it has handled."""

import json
from pathlib import Path

import pytest

from nightlab.input_record import (
    RECORD_FILE,
    InputRecord,
    InputRecordError,
    load_record,
    save_record,
)


def test_round_trip(tmp_path: Path) -> None:
    record = InputRecord(Path("/photos/in"), {"A.JPG", "B.ARW", "C\udcff.JPG"})
    save_record(tmp_path, record)
    assert load_record(tmp_path) == record
    data = json.loads((tmp_path / RECORD_FILE).read_text())
    assert data == {"format": 1, "input": "/photos/in", "files": ["A.JPG", "B.ARW", "C\udcff.JPG"]}
    assert [p.name for p in tmp_path.iterdir()] == [RECORD_FILE]  # no temporary file left


def test_a_job_without_an_input_folder(tmp_path: Path) -> None:
    save_record(tmp_path, InputRecord(None, set()))
    assert load_record(tmp_path) == InputRecord(None, set())


def test_a_missing_record_is_none(tmp_path: Path) -> None:
    assert load_record(tmp_path) is None


@pytest.mark.parametrize(
    "text",
    [
        "{",
        "[]",
        '{"format": 1}',
        '{"format": 2, "input": null, "files": []}',
        '{"format": 1, "input": 5, "files": []}',
        '{"format": 1, "input": null, "files": [1]}',
        '{"format": 1, "input": null, "files": "A.JPG"}',
        "[" * 100_000,
    ],
)
def test_a_damaged_record_is_an_error(tmp_path: Path, text: str) -> None:
    (tmp_path / RECORD_FILE).write_text(text)
    with pytest.raises(InputRecordError, match=RECORD_FILE):
        load_record(tmp_path)


def test_a_symlinked_record_is_not_followed(tmp_path: Path) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text('{"format": 1, "input": null, "files": []}')
    root = tmp_path / "root"
    root.mkdir()
    (root / RECORD_FILE).symlink_to(outside)
    with pytest.raises(InputRecordError):
        load_record(root)
    save_record(root, InputRecord(None, {"A.JPG"}))
    assert not (root / RECORD_FILE).is_symlink()
    assert outside.read_text() == '{"format": 1, "input": null, "files": []}'

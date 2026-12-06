"""exiftool must be new enough (CVE-2022-23935 is fixed in 12.38)."""

from pathlib import Path

import pytest

from nightlab.config import parse_config
from nightlab.registry import Registry
from nightlab.requirements import check_requirements
from nightlab.tools.exif import read_burst_info
from nightlab.tools.export_jpeg import JpegExport
from nightlab.tools.external import parse_version, program_version
from tests.fake_programs import EXIFTOOL, EXIFTOOL_JSON, install_program


@pytest.mark.parametrize(
    ("text", "expected"),
    [("12.38", (12, 38)), ("13.00\n", (13, 0)), ("12.4", (12, 4)), ("9.99", (9, 99))],
)
def test_parse_version(text: str, expected: tuple[int, ...]) -> None:
    assert parse_version(text) == expected


def test_parse_version_garbage() -> None:
    assert parse_version("not a version") is None


def errors(options: dict[str, str]) -> list[str]:
    data = {
        "steps": {"import": "link", "export": "jpeg"},
        "options": {"jpeg": options},
    }
    return check_requirements(parse_config(data), Registry([JpegExport]), {}).errors


def test_old_exiftool_is_a_config_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install_program(tmp_path, monkeypatch, "exiftool", EXIFTOOL)
    monkeypatch.setenv("FAKE_VERSION", "12.37")
    found = errors({"metadata": "exiftool"})
    assert len(found) == 1
    assert "12.38" in found[0] and "CVE-2022-23935" in found[0] and "12.37" in found[0]


@pytest.mark.parametrize("version", ["12.38", "12.40", "13.65"])
def test_new_enough_exiftool_is_fine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    install_program(tmp_path, monkeypatch, "exiftool", EXIFTOOL)
    monkeypatch.setenv("FAKE_VERSION", version)
    assert errors({"metadata": "exiftool"}) == []


def test_not_checked_when_exiftool_is_not_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_program(tmp_path, monkeypatch, "exiftool", EXIFTOOL)
    monkeypatch.setenv("FAKE_VERSION", "1.0")
    assert errors({}) == []


def test_version_is_asked_once_per_program(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = install_program(tmp_path, monkeypatch, "exiftool", EXIFTOOL)
    counter = tmp_path / "count"
    script = folder / "exiftool"
    script.write_text(
        script.read_text().replace(
            'echo "${FAKE_VERSION:-13.00}";', f"echo x >> {counter}; echo 13.00;"
        )
    )
    for _ in range(3):
        assert program_version("exiftool") == (13, 0)
    assert counter.read_text().count("x") == 1


def test_burst_information_is_not_read_with_a_vulnerable_exiftool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_program(tmp_path, monkeypatch, "exiftool", EXIFTOOL_JSON)
    monkeypatch.setenv("FAKE_VERSION", "12.10")
    monkeypatch.setenv("FAKE_ARGS", str(tmp_path / "args"))
    monkeypatch.setenv("FAKE_JSON", str(tmp_path / "j.json"))
    (tmp_path / "j.json").write_text("[]")
    assert read_burst_info([tmp_path / "a.ARW"]) == {}
    assert not (tmp_path / "args").exists()

"""`nightlab skin`: the colour of the skin of every face and the thresholds that fired."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightlab import skin_check
from nightlab.cli import main
from nightlab.tools.imageio import write_tiff16
from tests.onnx_fakes import install_detector, yunet_row
from tests.unit.test_skin_guard import FACE, MEDIUM, ORANGE, scene


@pytest.fixture
def one_face(monkeypatch: pytest.MonkeyPatch) -> Any:
    return install_detector(monkeypatch, lambda image: [yunet_row(*FACE)])


def photo(path: Path, rgb: tuple[int, int, int] = MEDIUM) -> Path:
    write_tiff16(path, (scene(rgb) * 65535).astype(np.uint16))
    return path


# ------------------------------------------------------------------- the photos
def test_a_photo_is_measured_face_by_face(one_face: Any, tmp_path: Path) -> None:
    rows = skin_check.check_photo(photo(tmp_path / "A.tif"))
    assert len(rows) == 1
    row = rows[0]
    assert row.photo == "A.tif" and row.face == 1
    assert row.before is not None and row.before.hue == pytest.approx(65.2, abs=1.0)
    assert row.natural is True and row.fired == []


def test_an_orange_skin_is_reported_with_the_threshold_that_fired(
    one_face: Any, tmp_path: Path
) -> None:
    rows = skin_check.check_photo(photo(tmp_path / "A.tif", ORANGE))
    assert rows[0].natural is False
    assert any("chroma" in fired for fired in rows[0].fired)


def test_a_black_and_white_photo_is_not_measured(one_face: Any, tmp_path: Path) -> None:
    rows = skin_check.check_photo(photo(tmp_path / "A.tif", (128, 128, 128)))
    assert rows[0].note == "black and white" and rows[0].natural is None


def test_a_photo_without_a_face_says_so(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    install_detector(monkeypatch, lambda image: [])
    rows = skin_check.check_photo(photo(tmp_path / "A.tif"))
    assert rows[0].note == "no face found"


def test_a_folder_is_walked(one_face: Any, tmp_path: Path) -> None:
    folder = tmp_path / "photos"
    folder.mkdir()
    photo(folder / "A.tif")
    photo(folder / "B.tif", ORANGE)
    rows = skin_check.check_paths([folder])
    assert [row.photo for row in rows] == ["A.tif", "B.tif"]


# --------------------------------------------------------------------- the report
def test_the_report_shows_what_the_guard_did(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "last_run": {
                    "applied": {
                        "A.tif": {
                            "style": {
                                "vlm_edit": {
                                    "skin_guard": {
                                        "faces": 1,
                                        "before": [{"hue": 65.2, "chroma": 0.115}],
                                        "baseline": [{"hue": 65.2, "chroma": 0.115}],
                                        "after": [{"hue": 58.0, "chroma": 0.138}],
                                        "target": [{"hue": 65.2, "chroma": 0.121}],
                                        "scale": 0.75,
                                        "corrections": [
                                            {
                                                "hue": 58.0,
                                                "chroma": 0.138,
                                                "target_hue": 65.2,
                                                "target_chroma": 0.121,
                                            }
                                        ],
                                        "settings": {"hue_min": 20.0, "chroma_max": 0.13},
                                    }
                                }
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    rows = skin_check.rows_from_report(path)
    assert len(rows) == 1
    row = rows[0]
    assert row.photo == "A.tif" and row.before is not None and row.after is not None
    assert row.before.hue == pytest.approx(65.2) and row.after.chroma == pytest.approx(0.138)
    assert row.natural is False
    assert any("chroma" in fired for fired in row.fired)
    assert "scaled to 75%" in row.note and "pulled back" in row.note


def test_a_report_without_skin_measurements_gives_no_rows(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"last_run": {}}), encoding="utf-8")
    assert skin_check.rows_from_report(path) == []


# ------------------------------------------------------------------------ table
def test_the_table_shows_the_numbers() -> None:
    rows = [
        skin_check.FaceRow(
            "A.tif",
            1,
            before=skin_check.guard.Skin(65.2, 0.115),
            after=skin_check.guard.Skin(58.0, 0.138),
            natural=False,
            fired=["the chroma is above the ceiling"],
        )
    ]
    text = skin_check.render(rows)
    assert "A.tif" in text and "65.2" in text and "58.0" in text
    assert "above the ceiling" in text


# ---------------------------------------------------------------------- the cli
def test_the_cli_prints_the_table_of_a_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    job = tmp_path / "job"
    (job / ".nightlab").mkdir(parents=True)
    (job / ".nightlab" / "report.json").write_text(
        json.dumps(
            {
                "last_run": {
                    "applied": {
                        "A.tif": {
                            "style": {
                                "adjust": {
                                    "skin_guard": {
                                        "faces": 1,
                                        "before": [{"hue": 65.2, "chroma": 0.115}],
                                        "after": [{"hue": 58.0, "chroma": 0.138}],
                                        "target": [{"hue": 65.2, "chroma": 0.121}],
                                        "scale": 1.0,
                                        "corrections": [],
                                        "settings": {},
                                    }
                                }
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert main(["skin", "--job", str(job)]) == 0
    out = capsys.readouterr().out
    assert "A.tif" in out and "65.2" in out


def test_the_cli_without_arguments_explains_itself(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["skin"]) == 1
    assert "--job" in capsys.readouterr().err


def test_the_cli_measures_photos(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], one_face: Any
) -> None:
    assert main(["skin", str(photo(tmp_path / "A.tif"))]) == 0
    out = capsys.readouterr().out
    assert "A.tif" in out and "65" in out

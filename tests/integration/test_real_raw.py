"""Optional end-to-end test on real RAW files.

Runs only when NIGHTLAB_TEST_RAW_DIR points to a folder with RAW files (and optionally
camera JPEG twins). Photos are only read, never copied into the repository.
"""

import json
import os
import time
from pathlib import Path

import pytest
from PIL import ExifTags, Image

from nightlab.cli import main
from nightlab.kinds import kind_of
from nightlab.photos import scan_folder

RAW_DIR = os.environ.get("NIGHTLAB_TEST_RAW_DIR")

pytestmark = pytest.mark.skipif(not RAW_DIR, reason="NIGHTLAB_TEST_RAW_DIR not set")


def test_default_pipeline_on_real_raws(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert RAW_DIR is not None
    input_dir = Path(RAW_DIR)
    photos = {s: p for s, p in scan_folder(input_dir).items() if "raw" in p.files}
    assert photos, "no RAW files found in NIGHTLAB_TEST_RAW_DIR"
    out = tmp_path / "out"

    started = time.perf_counter()
    code = main(["run", "--input", str(input_dir), "--output", str(out)])
    elapsed = time.perf_counter() - started
    per_photo = elapsed / len(photos)
    print(f"\nnightlab: {len(photos)} RAW photos in {elapsed:.1f}s ({per_photo:.1f}s/photo)")
    assert code == 0, capsys.readouterr()

    report = json.loads((out / ".nightlab" / "report.json").read_text())
    rejected = report["rejected"]
    scores = report["last_run"]["scores"]
    for stem in sorted(photos):
        sharpness = scores.get(stem, {}).get("sharpness")
        verdict = f"rejected: {rejected[stem]['reason']}" if stem in rejected else "kept"
        print(f"{stem}: sharpness {sharpness} ({verdict})")
    assert set(rejected) <= set(photos)
    assert len(rejected) < len(photos), "the default culling rejected every photo"

    for stem, photo in photos.items():
        if stem in rejected:
            assert not (out / f"{stem}.jpg").exists()
            continue
        jpeg = out / f"{stem}.jpg"
        assert jpeg.is_file(), f"missing output for {stem}"
        with Image.open(jpeg) as img:
            exif = img.getexif()
            sub = exif.get_ifd(ExifTags.IFD.Exif)
            assert sub.get(ExifTags.Base.DateTimeOriginal), f"{stem}: no DateTimeOriginal"
            assert exif.get(ExifTags.Base.Orientation) == 1
            width, height = img.size
        twin = photo.files.get("jpeg")
        if twin is not None and kind_of(twin) == "jpeg":
            with Image.open(twin) as ref:
                ref_w, ref_h = ref.size
                ref_orientation = ref.getexif().get(ExifTags.Base.Orientation, 1)
            if ref_orientation in (5, 6, 7, 8):
                ref_w, ref_h = ref_h, ref_w
            assert abs(width - ref_w) <= 16 and abs(height - ref_h) <= 16, stem

    # re-running is a no-op
    before = {p.name: p.stat().st_mtime_ns for p in out.iterdir() if p.is_file()}
    assert main(["run", "--output", str(out)]) == 0
    assert before == {p.name: p.stat().st_mtime_ns for p in out.iterdir() if p.is_file()}
    assert json.loads((out / ".nightlab" / "report.json").read_text())["rejected"] == rejected
    # originals untouched: still only the original files in the input folder
    assert not any(p.name.startswith(".nightlab") for p in input_dir.iterdir())

"""Builds the test set of the acceptance harness from a manifest of openly licensed photos.

    uv run python -m tests.acceptance.build_testset ROOT [--manifest FILE]

downloads the photos into `ROOT/sources/`, puts them into `ROOT/input/`, links them into
`ROOT/sets/<stage>/` and copies the manifest, so that `NIGHTLAB_TESTSET=ROOT` works with the
harness. The fields of a manifest entry are described at the top of `testset-manifest.toml`.
"""

import argparse
import os
import shutil
import sys
import time
import tomllib
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from nightlab import models
from nightlab.fileops import umask_mode
from nightlab.kinds import kind_of

MANIFEST = "testset-manifest.toml"
USER_AGENT = (
    "nightlab-testset-builder/1.0 (downloads openly licensed test photos one at a time)"
)

Entry = dict[str, Any]


def http_fetch(url: str, timeout: float) -> models.Response:
    """Like nightlab's own download fetch (https only), with a User-Agent that says who asks."""
    opener = urllib.request.build_opener(models.HttpsOnlyRedirectHandler)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    response: models.Response = opener.open(request, timeout=timeout)
    return response


def download(entry: Entry, dest: Path, fetch: models.Fetch) -> None:
    spec = models.ModelSpec(
        name=entry["id"],
        url=entry["url"],
        sha256=entry["sha256"],
        size=entry["size"],
        license=entry["license"],
        license_url=entry["license_url"],
        source=entry["page"],
    )
    deadline = models.download_deadline(spec.size)
    models._download(spec, dest, fetch, models.DEFAULT_TIMEOUT, deadline)


def link_or_copy(source: Path, dest: Path) -> None:
    """Make `dest` a hard link of `source` (a copy where linking fails), atomically."""
    if dest.exists() and not dest.is_symlink() and dest.samefile(source):
        return  # renaming a link over another link of the same file would leave both
    tmp = dest.with_name(f".tmp-{dest.name}")
    tmp.unlink(missing_ok=True)
    try:
        os.link(source, tmp)
    except OSError:
        shutil.copyfile(source, tmp)
    os.replace(tmp, dest)


def write_atomic(dest: Path, data: bytes) -> None:
    tmp = dest.with_name(f".tmp-{dest.name}")
    tmp.unlink(missing_ok=True)
    tmp.write_bytes(data)
    tmp.chmod(umask_mode())
    os.replace(tmp, dest)


def main(
    argv: Sequence[str] | None = None,
    *,
    fetch: models.Fetch = http_fetch,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    parser = argparse.ArgumentParser(description="Build the acceptance test set.")
    parser.add_argument("root", type=Path, help="folder of the test set")
    parser.add_argument(
        "--manifest", type=Path, default=Path(__file__).with_name(MANIFEST), metavar="FILE"
    )
    args = parser.parse_args(argv)
    root: Path = args.root
    manifest = args.manifest.read_bytes()
    photos: list[Entry] = tomllib.loads(manifest.decode("utf-8"))["photo"]

    sources, inp, sets = root / "sources", root / "input", root / "sets"
    for folder in (sources, inp, sets):
        folder.mkdir(parents=True, exist_ok=True)
    for entry in photos:
        download(entry, sources / entry["file"], fetch)
    wanted = [entry for entry in photos if entry.get("input", True)]
    for entry in wanted:
        link_or_copy(sources / entry["file"], inp / entry["file"])
        for stage in entry["stages"]:
            (sets / stage).mkdir(exist_ok=True)
            (sets / stage / entry["file"]).symlink_to(Path("../../input") / entry["file"])
    write_atomic(root / MANIFEST, manifest)
    raw = sum(1 for entry in wanted if kind_of(Path(entry["file"])) == "raw")
    print(f"done: {len(wanted)} photos ({raw} RAW) in {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

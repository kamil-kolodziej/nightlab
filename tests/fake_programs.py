"""Fake external programs (shell scripts on PATH) for tests."""

import os
import stat
from pathlib import Path

import pytest

#: A fake `darktable-cli`. It records its arguments (one per line) in $FAKE_ARGS and copies
#: $FAKE_TIFF to the output path (the first argument ending in .tif). $FAKE_MODE changes
#: its behaviour: ok, fail, hang, nooutput, writexmp, rename.
DARKTABLE = r"""#!/bin/sh
printf '%s\n' "$@" > "$FAKE_ARGS"
pwd > "$FAKE_ARGS.cwd"
input="$1"
out=""
cfg=""
prev=""
for a in "$@"; do
  case "$a" in *.tif) out="$a" ;; esac
  if [ "$prev" = "--configdir" ]; then cfg="$a"; fi
  prev="$a"
done
if [ -n "$cfg" ] && [ -d "$cfg" ]; then
  ls -A "$cfg" > "$FAKE_ARGS.cfg"
  if [ "$FAKE_MODE" = "writeconfig" ]; then
    echo "changed by darktable" >> "$cfg/darktablerc"
    echo "new" > "$cfg/new-file"
    echo "changed" >> "$cfg/data.db"
  fi
fi
case "$FAKE_MODE" in
  fail) echo "darktable: something went wrong" >&2; exit 3 ;;
  locked) echo "ERROR: cannot acquire the database lock (another instance)" >&2; exit 1 ;;
  hang) sleep 30; exit 0 ;;
  nooutput) exit 0 ;;
  writexmp) printf 'xmp' > "$input.xmp" ;;
  rename) cp "$FAKE_TIFF" "${out%.tif}_01.tif"; exit 0 ;;
esac
cp "$FAKE_TIFF" "$out"
exit 0
"""


def install_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, script: str
) -> Path:
    """Put an executable `name` first on PATH; returns its folder."""
    folder = tmp_path / "fake-bin"
    folder.mkdir(exist_ok=True)
    exe = folder / name
    exe.write_text(script)
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(folder) + os.pathsep + os.environ.get("PATH", ""))
    return folder


#: A fake `exiftool`: records its arguments (one per line) in $FAKE_ARGS; $FAKE_MODE=fail
#: makes it exit with an error.
EXIFTOOL = r"""#!/bin/sh
if [ "$1" = "-ver" ]; then echo "${FAKE_VERSION:-13.00}"; exit 0; fi
printf '%s\n' "$@" > "$FAKE_ARGS"
if [ "$FAKE_MODE" = "fail" ]; then
  echo "Error: File format error" >&2
  exit 2
fi
echo "    1 image files updated"
exit 0
"""

#: A fake `exiftool` for burst information: prints the contents of $FAKE_JSON and records its
#: arguments (one per line) in $FAKE_ARGS. $FAKE_MODE=fail makes it exit with an error.
EXIFTOOL_JSON = r"""#!/bin/sh
if [ "$1" = "-ver" ]; then echo "${FAKE_VERSION:-13.00}"; exit 0; fi
printf '%s\n' "$@" > "$FAKE_ARGS"
if [ "$FAKE_MODE" = "fail" ]; then
  echo "Error: boom" >&2
  exit 1
fi
cat "$FAKE_JSON"
"""

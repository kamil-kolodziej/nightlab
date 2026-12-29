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


#: A fake `llama-server` (a Python script): serves /health and /v1/chat/completions on the
#: --host/--port it is given, using only the standard library. $FAKE_ARGS receives its
#: arguments (one per line), $FAKE_PID_FILE its pid and the pid of a child process.
#: $FAKE_MODE: ok, die (exits at once), hang (never healthy), slow (503 for two polls),
#: $FAKE_ANSWER: the JSON text returned as the model's answer.
#: $FAKE_NO_GPU: prints to stderr, before listening, what llama.cpp prints when it finds no
#: usable GPU: about --gpu-layers, or about --gpu-layers-draft if the value is "draft".
LLAMA_SERVER = r"""#!__PYTHON__
import json, os, subprocess, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]
with open(os.environ["FAKE_ARGS"], "w") as handle:
    handle.write("\n".join(args) + "\n")
mode = os.environ.get("FAKE_MODE", "ok")
if mode == "die":
    sys.stderr.write("error: failed to load model (fake)\n")
    sys.exit(3)
if os.environ.get("FAKE_STUBBORN"):
    child = subprocess.Popen(["sh", "-c", "trap '' TERM; sleep 60"])
else:
    child = subprocess.Popen(["sleep", "60"])
with open(os.environ["FAKE_PID_FILE"], "w") as handle:
    handle.write(f"{os.getpid()} {child.pid}\n")
if os.environ.get("FAKE_NO_GPU"):
    option = "--gpu-layers-draft" if os.environ["FAKE_NO_GPU"] == "draft" else "--gpu-layers"
    sys.stderr.write(
        f"warning: no usable GPU found, {option} option will be ignored\n"
        "warning: one possible reason is that llama.cpp was compiled without GPU support\n"
        "warning: consult docs/build.md for compilation instructions\n"
    )
    sys.stderr.flush()
host = args[args.index("--host") + 1]
port = int(args[args.index("--port") + 1])
polls = {"n": 0}
key = os.environ.get("LLAMA_API_KEY")
if key:
    with open(os.environ["FAKE_ARGS"] + ".key", "w") as handle:
        handle.write(key)
enforce = bool(key) and not os.environ.get("FAKE_NOAUTH")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _denied(self):
        if enforce and self.headers.get("Authorization") != f"Bearer {key}":
            self._send(401, {"error": {"message": "Invalid API Key"}})
            return True
        return False

    def do_GET(self):
        if self.path == "/health":
            polls["n"] += 1
            if mode == "hang" or (mode == "slow" and polls["n"] <= 2):
                return self._send(503, {"error": {"message": "Loading model"}})
            return self._send(200, {"status": "ok"})
        if self.path == "/props":
            if self._denied():
                return
            shown = os.environ.get("FAKE_MODEL_PATH") or args[args.index("-m") + 1]
            return self._send(200, {"model_path": shown, "modalities": {"vision": True}})
        self._send(404, {})

    def do_POST(self):
        if self._denied():
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        with open(os.environ["FAKE_ARGS"] + ".request", "w") as handle:
            json.dump(body, handle)
        if mode == "http500":
            return self._send(500, {"error": {"message": "fake failure"}})
        if mode == "slow_answer":
            time.sleep(float(os.environ.get("FAKE_DELAY", "3")))
        answer = os.environ.get("FAKE_ANSWER", "{}")
        self._send(200, {"choices": [{"finish_reason": "stop", "message": {"content": answer}}]})


HTTPServer((host, port), Handler).serve_forever()
"""


def install_llama_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put the fake `llama-server` first on PATH; returns the folder."""
    import sys

    return install_program(
        tmp_path, monkeypatch, "llama-server", LLAMA_SERVER.replace("__PYTHON__", sys.executable)
    )

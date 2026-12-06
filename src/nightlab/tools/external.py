"""Running external programs: argument lists only (never a shell), with a timeout."""

import os
import re
import shutil
import signal
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nightlab.tools.base import PhotoError

#: How much of a program's output is kept in error messages.
TAIL_CHARS = 600


@dataclass(frozen=True)
class ProgramResult:
    returncode: int
    stdout: str
    stderr: str

    @property
    def error_text(self) -> str:
        """The end of stderr (or stdout), for error messages."""
        text = (self.stderr.strip() or self.stdout.strip())[-TAIL_CHARS:]
        return text or "no output"


def run_program(
    args: Sequence[str],
    timeout: float,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> ProgramResult:
    """Run `args` without a shell. On timeout the whole process group is killed and a
    `PhotoError` is raised; a missing program is a `PhotoError` too."""
    name = Path(args[0]).name
    try:
        process = subprocess.Popen(
            list(args),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=None if env is None else dict(env),
            text=True,
            errors="replace",
            start_new_session=True,
        )
    except OSError as exc:
        raise PhotoError(f"cannot run {name}: {exc.strerror or exc}") from exc
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(process)
        raise PhotoError(f"{name} timed out after {timeout:g} s") from None
    except BaseException:  # Ctrl+C, SIGTERM handlers, ...: leave no orphans behind
        _kill_group(process)
        raise
    return ProgramResult(process.returncode, stdout, stderr)


def _kill_group(process: "subprocess.Popen[str]") -> None:
    """SIGKILL the program's whole process group and reap it."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        process.kill()
    try:
        process.communicate()
    except (OSError, ValueError):
        process.wait()


#: Programs that must be at least this version, with the reason.
MINIMUM_VERSIONS: dict[str, tuple[tuple[int, ...], str]] = {
    "exiftool": ((12, 38), "CVE-2022-23935, code execution through crafted file names"),
}
_VERSIONS: dict[str, tuple[int, ...] | None] = {}


def parse_version(text: str) -> tuple[int, ...] | None:
    """`12.38` -> (12, 38); None if the text has no version number."""
    found = re.match(r"\s*(\d+)\.(\d+)", text)
    return (int(found.group(1)), int(found.group(2))) if found else None


def program_version(program: str) -> tuple[int, ...] | None:
    """The version a program reports with `-ver` (asked once per executable and process)."""
    path = shutil.which(program)
    if path is None:
        return None
    if path not in _VERSIONS:
        try:
            result = run_program([path, "-ver"], timeout=15)
            _VERSIONS[path] = parse_version(result.stdout) if result.returncode == 0 else None
        except PhotoError:
            _VERSIONS[path] = None
    return _VERSIONS[path]


def version_problem(program: str) -> str | None:
    """A message if `program` is older than its required minimum version, else None."""
    minimum = MINIMUM_VERSIONS.get(program)
    found = program_version(program) if minimum else None
    if minimum is None or found is None or found >= minimum[0]:
        return None
    wanted = ".".join(map(str, minimum[0]))
    return (
        f"{program} {'.'.join(map(str, found))} is too old: version {wanted} or newer is "
        f"required ({minimum[1]})"
    )

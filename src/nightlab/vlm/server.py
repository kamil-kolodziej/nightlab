"""The llama.cpp server: process management and a loopback-only HTTP transport."""

import contextlib
import http.client
import json
import logging
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any, Protocol
from urllib.parse import urlsplit

from nightlab.vlm.errors import VlmStartError, VlmTimeoutError, VlmTransportError
from nightlab.vlm.safeio import open_private_log, read_small_file, write_private_file
from nightlab.vlm.settings import VlmSettings

log = logging.getLogger(__name__)

PROGRAM = "llama-server"
LOOPBACK = "127.0.0.1"
#: How long the model may take to load before the start is given up.
DEFAULT_START_TIMEOUT = 600.0
#: How long an already running server may take to become ready (it may still be loading the
#: model when the owner starts nightlab).
EXTERNAL_START_TIMEOUT = DEFAULT_START_TIMEOUT
POLL_INTERVAL = 0.2
STOP_GRACE = 8.0
#: Replies larger than this are refused (a model answer is a few hundred bytes).
MAX_REPLY_BYTES = 8 * 1024 * 1024
LOG_TAIL = 600
#: The server's log is trimmed to its last `LOG_KEEP` bytes when it grows beyond `LOG_MAX`.
LOG_MAX = 4 * 1024 * 1024
LOG_KEEP = 512 * 1024
#: How long the program may take to print its options (`--help`).
HELP_TIMEOUT = 20.0


class Transport(Protocol):
    def chat(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]: ...


class Server(Protocol):
    def start(self) -> Transport: ...

    def stop(self) -> None: ...


class HttpTransport:
    """JSON over HTTP to one server. Uses `http.client` directly: no proxies, no redirects."""

    def __init__(self, base_url: str, token: str | None = None) -> None:
        self._token = token
        parts = urlsplit(base_url)
        self._https = parts.scheme == "https"
        self._host = parts.hostname or LOOPBACK
        self._port = parts.port or (443 if self._https else 80)
        self.base_url = base_url

    def _connection(self, timeout: float) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self._https else http.client.HTTPConnection
        return cls(self._host, self._port, timeout=timeout)

    def _headers(self, authenticated: bool = True) -> dict[str, str]:
        if authenticated and self._token:
            return {"Authorization": f"Bearer {self._token}"}
        return {}

    def health(self, timeout: float = 2.0) -> int | None:
        """HTTP status of `/health`, or None if nothing answers."""
        try:
            conn = self._connection(timeout)
            try:
                conn.request("GET", "/health", headers=self._headers())
                response = conn.getresponse()
                response.read(1024)
                return response.status
            finally:
                conn.close()
        except (OSError, http.client.HTTPException):
            return None

    def props(self, timeout: float = 5.0, authenticated: bool = True) -> dict[str, Any] | None:
        """The server's `/props` (it names the loaded model), or None."""
        try:
            conn = self._connection(timeout)
            try:
                conn.request("GET", "/props", headers=self._headers(authenticated))
                response = conn.getresponse()
                data = response.read(MAX_REPLY_BYTES)
                status = response.status
            finally:
                conn.close()
            parsed = json.loads(data) if status == 200 else None
        except (OSError, http.client.HTTPException, ValueError, RecursionError):
            return None
        return parsed if isinstance(parsed, dict) else None

    def answers_without_token(self, timeout: float = 5.0) -> bool:
        """Does `/props` answer 200 to a request that carries no token?"""
        return self.props(timeout, authenticated=False) is not None

    def chat(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        """Ask the server for an answer.

        `timeout` is the limit of the whole exchange: the timeout of the socket alone would
        not stop a server that sends its answer in small pieces, one piece per timeout.
        """
        body = json.dumps(payload).encode()
        deadline = time.monotonic() + timeout
        try:
            conn = self._connection(timeout)
            try:
                conn.connect()
                self._set_timeout(conn, deadline)
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=body,
                    headers={"Content-Type": "application/json", **self._headers()},
                )
                self._set_timeout(conn, deadline)
                response = conn.getresponse()
                declared = response.getheader("Content-Length")
                data = self._read_body(response, conn, deadline)
                status = response.status
            finally:
                conn.close()
        except TimeoutError as exc:
            raise VlmTimeoutError(f"no answer within {timeout:g} s") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise VlmTransportError(f"cannot reach the server: {exc}") from exc
        expected = _content_length(declared)
        if expected is not None and len(data) != expected:
            raise VlmTransportError(
                f"the reply was cut short ({len(data)} of {expected} bytes)"
            )
        try:
            parsed = json.loads(data)
        except (ValueError, RecursionError):  # RecursionError: absurdly nested JSON
            parsed = None
        if status >= 400:
            message = ""
            if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
                message = str(parsed["error"].get("message", ""))
            raise VlmTransportError(
                f"HTTP {status}: {message or data[:200].decode(errors='replace')}"
            )
        if not isinstance(parsed, dict):
            raise VlmTransportError("the reply is not a JSON object")
        return parsed

    @staticmethod
    def _set_timeout(conn: http.client.HTTPConnection, deadline: float) -> None:
        """Shorten the timeout of the socket to the time that is left."""
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("the deadline of the request has passed")
        sock = conn.sock
        if sock is None:
            return
        try:
            sock.settimeout(left)
        except OSError:
            pass

    @classmethod
    def _read_body(
        cls, response: http.client.HTTPResponse, conn: http.client.HTTPConnection, deadline: float
    ) -> bytes:
        """The whole body of the reply, with the deadline as its limit."""
        chunks: list[bytes] = []
        total = 0
        while True:
            cls._set_timeout(conn, deadline)
            chunk = response.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_REPLY_BYTES:
                raise VlmTransportError("the reply is unreasonably large")
            chunks.append(chunk)
        return b"".join(chunks)


def free_port() -> int:
    """A currently unused TCP port on the loopback interface."""
    with socket.socket() as probe:
        probe.bind((LOOPBACK, 0))
        port: int = probe.getsockname()[1]
    return port


def _content_length(header: str | None) -> int | None:
    """The length the server announced, or None when it announced none."""
    if header is None:
        return None
    try:
        length = int(header)
    except ValueError:
        return None
    return length if length >= 0 else None


def pdeathsig_preexec() -> Callable[[], None] | None:
    """A `preexec_fn` that asks the kernel to SIGTERM the server when nightlab dies, however it
    dies (SIGKILL, out-of-memory kill). Linux only; None elsewhere."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
    except OSError:
        return None

    def preexec() -> None:
        libc.prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG

    return preexec


def process_start_time(pid: int) -> str | None:
    """The start time (clock ticks since boot) of a process from /proc, or None."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat[stat.rindex(")") + 2 :].split()[19]
    except (OSError, ValueError, IndexError):
        return None


def kill_stale_server(pid_path: Path) -> bool:
    """Kill a `llama-server` left behind by a nightlab that died without cleaning up.

    The pidfile holds the pid and the start time; the process is only touched if both still
    match and its command line is a llama-server (so a reused pid is never hit). The whole
    process group is signalled only if the server leads it; a server in any other group,
    nightlab's own included, is signalled alone. Returns True if a server was killed. The
    pidfile is removed in any case.
    """
    raw = read_small_file(pid_path)
    pid_path.unlink(missing_ok=True)
    try:
        pid_text, started = (raw or b"").decode().split()
        pid = int(pid_text)
    except ValueError:
        return False
    if pid <= 1 or pid == os.getpid():
        return False
    handle = _open_pidfd(pid)  # pins the process: the pid cannot be reused from here on
    try:
        if process_start_time(pid) != started:
            return False
        try:
            words = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except OSError:
            return False
        # the program itself (or, for a script, its interpreter followed by the script)
        if PROGRAM not in {Path(w.decode(errors="replace")).name for w in words[:2]}:
            return False
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if not _signal_stale(pid, handle, sig):
                break
            time.sleep(0.3)
        return True
    finally:
        if handle is not None:
            os.close(handle)


def _open_pidfd(pid: int) -> int | None:
    opener = getattr(os, "pidfd_open", None)
    if opener is None:
        return None
    try:
        return int(opener(pid))
    except OSError:
        return None


def _signal_stale(pid: int, handle: int | None, sig: signal.Signals) -> bool:
    """Signal the stale server (its group only if it leads one that is not ours); False if it
    is gone."""
    try:
        pgid = os.getpgid(pid)
        if pgid == pid and pgid != os.getpgrp():
            os.killpg(pgid, sig)
        elif handle is not None:
            signal.pidfd_send_signal(handle, sig)
        else:
            os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        return False
    return True


class LlamaServer:
    """A `llama-server` process started by nightlab on 127.0.0.1 and a free port."""

    def __init__(
        self,
        settings: VlmSettings,
        model: Path,
        mmproj: Path,
        log_path: Path | None = None,
        start_timeout: float = DEFAULT_START_TIMEOUT,
        pid_path: Path | None = None,
    ) -> None:
        self.settings = settings
        self.model = model
        self.mmproj = mmproj
        self.log_path = log_path
        self.pid_path = pid_path
        self.start_timeout = start_timeout
        #: the physical batch size that is really passed to the server (None = its default)
        self._ubatch = settings.ubatch
        self._process: subprocess.Popen[bytes] | None = None
        self._log: IO[bytes] | None = None
        self._transport: HttpTransport | None = None
        self._token = ""

    def arguments(self, program: str, port: int) -> list[str]:
        s = self.settings
        return [
            program,
            "-m",
            str(self.model),
            "--mmproj",
            str(self.mmproj),
            "--host",
            LOOPBACK,
            "--port",
            str(port),
            "-ngl",
            str(s.gpu_layers),
            "-c",
            str(s.context),
            "-t",
            str(s.threads),
            "-np",
            "1",
            "--no-webui",
            *(["--no-mmproj-offload"] if s.gpu_layers == 0 else []),
            *(["-ub", str(self._ubatch)] if self._ubatch is not None else []),
        ]

    def _supports_ubatch(self, program: str) -> bool:
        """Whether the installed `llama-server` knows the `ubatch` option.

        The option is asked of the program itself (`--help`), so that an old build is not
        started with an argument it does not understand (it would refuse to start).
        """
        try:
            done = subprocess.run(
                [program, "--help"],
                capture_output=True,
                timeout=HELP_TIMEOUT,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            log.warning("cannot ask %s for its options (%s)", PROGRAM, exc)
            return False
        text = (done.stdout or b"") + (done.stderr or b"")
        return b"ubatch" in text.lower()

    def start(self) -> HttpTransport:
        program = shutil.which(PROGRAM)
        if program is None:
            raise VlmStartError(
                f"the program {PROGRAM!r} (llama.cpp) is not on PATH; install llama.cpp "
                "(with the Vulkan or CUDA backend for GPU use) or set [vlm] endpoint"
            )
        port = free_port()
        if (
            self.settings.ubatch is not None
            and self._ubatch is not None
            and not self._supports_ubatch(program)
        ):
            log.warning(
                "the installed %s does not know the option 'ubatch'; it is not passed "
                "(the server uses its own default)",
                PROGRAM,
            )
            self._ubatch = None
        self._log = self._open_log()
        self._token = secrets.token_urlsafe(32)
        arguments = self.arguments(program, port)
        log.debug("starting %s: %s", PROGRAM, " ".join(arguments))
        try:
            self._process = subprocess.Popen(
                arguments,
                env={**os.environ, "LLAMA_API_KEY": self._token},
                stdin=subprocess.DEVNULL,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=pdeathsig_preexec(),
            )
        except OSError as exc:
            self._close_log()
            raise VlmStartError(f"cannot run {PROGRAM}: {exc.strerror or exc}") from exc
        self._write_pidfile()
        transport = HttpTransport(f"http://{LOOPBACK}:{port}", self._token)
        self._transport = transport
        try:
            self._wait_until_ready(transport)
        except BaseException:
            self.stop()
            raise
        return transport

    def _open_log(self) -> IO[bytes]:
        if self.log_path is None:
            return tempfile.TemporaryFile(mode="w+b")
        return os.fdopen(open_private_log(self.log_path), "w+b")

    def _wait_until_ready(self, transport: HttpTransport) -> None:
        assert self._process is not None
        deadline = time.monotonic() + self.start_timeout
        while True:
            code = self._process.poll()
            if code is not None:
                raise VlmStartError(
                    f"{PROGRAM} exited with code {code} before it was ready: {self._log_tail()}"
                )
            if transport.health() == 200:
                self._verify_identity(transport)
                return
            if time.monotonic() >= deadline:
                raise VlmStartError(
                    f"{PROGRAM} did not become ready within {self.start_timeout:g} s "
                    f"(last output: {self._log_tail()})"
                )
            time.sleep(POLL_INTERVAL)

    def _verify_identity(self, transport: HttpTransport) -> None:
        """The process is still ours and the server on the port runs the expected model (a
        foreign server on a reused port must never be used)."""
        assert self._process is not None
        if self._process.poll() is not None:
            raise VlmStartError(f"{PROGRAM} exited right after it became ready: {self.log_tail()}")
        if transport.answers_without_token():
            raise VlmStartError(
                f"the server on {transport.base_url} answers without the token that was given "
                f"to the {PROGRAM} that was started: it is a foreign server"
            )
        props = transport.props()
        shown = props.get("model_path") if props else None
        if not isinstance(shown, str) or Path(shown).name != self.model.name:
            raise VlmStartError(
                f"the server on port {transport.base_url} does not report the model "
                f"{self.model.name!r} (it says {shown!r}); it is not the {PROGRAM} that was started"
            )

    def check(self) -> None:
        """Raise `VlmStartError` if the server process is gone; keeps the log small."""
        if self._process is None:
            raise VlmStartError(f"{PROGRAM} is not running")
        code = self._process.poll()
        if code is not None:
            raise VlmStartError(f"{PROGRAM} exited with code {code}: {self.log_tail()}")
        self._trim_log()

    def _trim_log(self) -> None:
        log = self._log
        if log is None:
            return
        try:
            if os.fstat(log.fileno()).st_size <= LOG_MAX:
                return
            log.seek(-LOG_KEEP, os.SEEK_END)
            keep = log.read()
            os.ftruncate(log.fileno(), 0)  # the server appends (O_APPEND): no hole follows
            log.write(keep)
            log.flush()
        except (OSError, ValueError):
            return

    def restart(self) -> HttpTransport:
        """Stop the server and start a new one (after a request hung)."""
        self.stop()
        return self.start()

    def _write_pidfile(self) -> None:
        if self.pid_path is None or self._process is None:
            return
        started = process_start_time(self._process.pid) or "0"
        try:
            write_private_file(self.pid_path, f"{self._process.pid} {started}\n".encode())
        except OSError as exc:
            log.warning("cannot write %s: %s", self.pid_path, exc)

    def log_tail(self) -> str:
        return self._log_tail()

    def _log_tail(self) -> str:
        if self._log is None:
            return "no output"
        try:
            self._log.flush()
            self._log.seek(0, os.SEEK_END)
            size = self._log.tell()
            self._log.seek(max(0, size - LOG_TAIL))
            text = self._log.read().decode(errors="replace")
        except (OSError, ValueError):
            return "no output"
        return " | ".join(line for line in text.splitlines() if line.strip()) or "no output"

    def stop(self) -> None:
        """Terminate the server's whole process group; safe to call more than once. Interrupt
        and termination signals are ignored meanwhile, so the cleanup always completes."""
        process, self._process = self._process, None
        with _signals_ignored():
            try:
                if process is not None:
                    _terminate_group(process)
            finally:
                self._close_log()
                if self.pid_path is not None:
                    self.pid_path.unlink(missing_ok=True)  # removes a symlink itself

    def _close_log(self) -> None:
        log, self._log = self._log, None
        if log is not None:
            log.close()


@contextlib.contextmanager
def _signals_ignored() -> Iterator[None]:
    """Ignore SIGINT and SIGTERM for the duration (only possible in the main thread)."""
    saved: dict[signal.Signals, Any] = {}
    try:
        for number in (signal.SIGINT, signal.SIGTERM):
            saved[number] = signal.signal(number, signal.SIG_IGN)
    except ValueError:  # not the main thread
        saved.clear()
    try:
        yield
    finally:
        for number, handler in saved.items():
            signal.signal(number, handler)


def _terminate_group(process: "subprocess.Popen[bytes]") -> None:
    """SIGTERM the process group, wait a few seconds, then SIGKILL the whole group: also after
    the leader has gone, because its children may have outlived it."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=STOP_GRACE)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        process.kill()


class _ExternalServer:
    """An already running server: only checked, never started or stopped."""

    def __init__(self, endpoint: str, start_timeout: float, api_key_env: str | None) -> None:
        self.endpoint = endpoint
        self.start_timeout = start_timeout
        self.api_key_env = api_key_env

    def start(self) -> HttpTransport:
        token = None
        if self.api_key_env:
            token = os.environ.get(self.api_key_env)
            if not token:
                raise VlmStartError(
                    f"[vlm] api_key_env names the variable {self.api_key_env!r}, "
                    "which is not set in the environment"
                )
        transport = HttpTransport(self.endpoint, token)
        deadline = time.monotonic() + self.start_timeout
        while transport.health() != 200:
            if time.monotonic() >= deadline:
                raise VlmStartError(
                    f"no VLM server is ready at {self.endpoint} (checked /health for "
                    f"{self.start_timeout:g} s)"
                )
            time.sleep(POLL_INTERVAL)
        return transport

    def stop(self) -> None:
        return None


def external_server(
    endpoint: str, start_timeout: float = EXTERNAL_START_TIMEOUT, api_key_env: str | None = None
) -> Server:
    return _ExternalServer(endpoint, start_timeout, api_key_env)

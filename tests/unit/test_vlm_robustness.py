"""A model server that dies, hangs, lies or is killed with its parent; broken replies and caches."""

import errno
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from nightlab import vlm
from nightlab.clean import sweep_stale
from nightlab.vlm import (
    HttpTransport,
    Prompt,
    VlmRequest,
    VlmSettings,
    VlmStartError,
    VlmTimeoutError,
    VlmTransportError,
    server,
)
from tests.fake_programs import install_llama_server
from tests.processes import alive, assert_gone
from tests.unit.test_vlm_server import make_server
from tests.vlm_fakes import FakeServer, FakeTransport, make_runtime

SCHEMA = {
    "type": "object",
    "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 5}},
    "required": ["n"],
    "additionalProperties": False,
}
GOOD = {"n": 3}


def request(**changes: Any) -> VlmRequest:
    values: dict[str, Any] = {
        "photo": "P1", "tool": "t", "step": "cull", "prompt": Prompt("p", 1, "sys"),
        "user_text": "q", "images": [b"img"], "schema": SCHEMA, "schema_version": 1,
        "fallback": "kept the photo",
    }  # fmt: skip
    values.update(changes)
    return VlmRequest(**values)


class CheckedServer(FakeServer):
    def __init__(self, transport: FakeTransport) -> None:
        super().__init__(transport)
        self.alive = True
        self.restarts = 0

    def check(self) -> None:
        if not self.alive:
            raise VlmStartError("llama-server exited with code 9: out of memory")

    def restart(self) -> FakeTransport:
        self.restarts += 1
        return self.transport

    def log_tail(self) -> str:
        return "ggml_vulkan: device lost"


# ------------------------------------------------------------- death, hang, restart
def test_a_dead_server_stops_the_run_before_the_next_request() -> None:
    transport = FakeTransport([GOOD])
    fake = CheckedServer(transport)
    runtime, _, _, _ = make_runtime(server=fake)
    assert runtime.ask(request()) == GOOD
    fake.alive = False
    with pytest.raises(VlmStartError, match="out of memory"):
        runtime.ask(request(user_text="again"))
    assert len(transport.payloads) == 1


def test_questions_that_fail_in_a_row_stop_the_run_with_the_server_log() -> None:
    fake = CheckedServer(FakeTransport([VlmTransportError("connection reset")]))
    runtime, _, _, report = make_runtime(server=fake)
    assert runtime.ask(request(user_text="1")) is None
    assert runtime.ask(request(user_text="2")) is None
    with pytest.raises(VlmStartError, match="device lost"):
        runtime.ask(request(user_text="3"))
    assert report.fallbacks("cull") == 3


def test_a_good_answer_resets_the_count_of_failed_questions() -> None:
    bad = VlmTransportError("x")
    answers: list[Any] = [bad, bad, bad, bad, bad, bad, GOOD, bad, bad, bad, bad, bad, bad]
    runtime, _, _, _ = make_runtime(answers, server=CheckedServer(FakeTransport(answers)))
    results = [runtime.ask(request(user_text=str(i))) for i in range(4)]
    assert results == [None, None, GOOD, None]


def test_a_timeout_restarts_the_server_so_the_slot_is_free() -> None:
    fake = CheckedServer(FakeTransport([VlmTimeoutError("no answer within 300 s"), GOOD]))
    runtime, _, _, report = make_runtime(server=fake)
    assert runtime.ask(request()) == GOOD
    assert fake.restarts == 1 and report.problems[0].kind == "timeout"


def test_invalid_answers_do_not_restart_the_server() -> None:
    fake = CheckedServer(FakeTransport(["bad", GOOD]))
    runtime, _, _, _ = make_runtime(server=fake)
    assert runtime.ask(request()) == GOOD and fake.restarts == 0


# ------------------------------------------------------------------ broken replies
def test_deeply_nested_json_is_an_invalid_answer_that_is_retried() -> None:
    runtime, _, _, report = make_runtime(["[" * 200_000, GOOD])
    assert runtime.ask(request()) == GOOD
    assert report.problems[0].kind == "invalid_json"


def test_a_deeply_nested_cache_file_is_ignored(tmp_path: Path) -> None:
    cache = tmp_path / "vlm-cache"
    runtime, transport, _, _ = make_runtime([GOOD], cache_dir=cache)
    runtime.ask(request())
    (path,) = cache.iterdir()
    path.write_text("[" * 200_000)
    assert runtime.ask(request()) == GOOD and len(transport.payloads) == 2


def serve_once(body: bytes, status: int = 200) -> tuple[int, Any]:
    import socket
    import threading

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    def answer() -> None:
        conn, _ = listener.accept()
        conn.recv(65536)
        head = f"HTTP/1.1 {status} X\r\nContent-Length: {len(body)}\r\n\r\n".encode()
        conn.sendall(head + body)
        conn.close()
        listener.close()

    thread = threading.Thread(target=answer, daemon=True)
    thread.start()
    return listener.getsockname()[1], thread


def test_oversized_replies_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "MAX_REPLY_BYTES", 100)
    port, thread = serve_once(b"x" * 500)
    with pytest.raises(VlmTransportError, match="unreasonably large"):
        HttpTransport(f"http://127.0.0.1:{port}").chat({"messages": []}, timeout=5)
    thread.join(2)


@pytest.mark.parametrize("body", [b"[1, 2]", b"3", b"not json", b"[" * 100000])
def test_replies_that_are_not_json_objects_are_transport_errors(body: bytes) -> None:
    port, thread = serve_once(body)
    with pytest.raises(VlmTransportError):
        HttpTransport(f"http://127.0.0.1:{port}").chat({"messages": []}, timeout=5)
    thread.join(2)


# ----------------------------------------------------------------- cache write errors
def test_a_failing_cache_write_does_not_lose_the_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def full(*args: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    runtime, _, _, report = make_runtime([GOOD], cache_dir=tmp_path / "vlm-cache")
    monkeypatch.setattr(os, "replace", full)
    assert runtime.ask(request()) == GOOD
    assert "cannot write to the VLM cache" in caplog.text
    assert not [p for p in (tmp_path / "vlm-cache").iterdir() if p.name.startswith(".tmp")]
    assert report.problems == []


# ------------------------------------------------------------- the external endpoint
def test_an_external_server_is_not_reported_as_stopped() -> None:
    runtime, _, _, report = make_runtime(
        [GOOD], settings=VlmSettings(endpoint="http://127.0.0.1:9")
    )
    runtime.ask(request())
    runtime.close()
    assert report.server_started and report.server_stopped is None


# -------------------------------------------------------------------- the real process
def test_gpu_layers_zero_means_cpu_only_for_the_projector_too(
    fake_server: dict[str, Path],
    tmp_path: Path,
) -> None:
    cpu = make_server(fake_server, tmp_path, gpu_layers=0).arguments("llama-server", 1)
    gpu = make_server(fake_server, tmp_path, gpu_layers=99).arguments("llama-server", 1)
    assert "--no-mmproj-offload" in cpu and "--no-mmproj-offload" not in gpu


def test_a_foreign_server_on_the_port_is_not_used(
    fake_server: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_MODEL_PATH", "/somewhere/other-model.gguf")
    with pytest.raises(VlmStartError, match="does not report the model"):
        make_server(fake_server, tmp_path).start()


def test_check_reports_a_dead_process_with_its_log(
    fake_server: dict[str, Path],
    tmp_path: Path,
) -> None:
    instance = make_server(fake_server, tmp_path)
    instance.start()
    try:
        instance.check()
        parent, _ = (int(x) for x in fake_server["pids"].read_text().split())
        os.killpg(parent, signal.SIGKILL)
        time.sleep(0.3)
        with pytest.raises(VlmStartError, match="exited with code"):
            instance.check()
    finally:
        instance.stop()


def test_children_that_survive_the_leader_are_killed_too(
    fake_server: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_STUBBORN", "1")  # the child ignores SIGTERM
    monkeypatch.setattr(server, "STOP_GRACE", 0.5)
    instance = make_server(fake_server, tmp_path)
    instance.start()
    _, child = (int(x) for x in fake_server["pids"].read_text().split())
    instance.stop()
    assert_gone(child)


def test_stop_finishes_its_cleanup_even_when_interrupted(
    fake_server: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # whatever disposition the test runner inherited (it may ignore SIGINT), start from the default
    inherited = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        _interrupted_stop(fake_server, tmp_path, monkeypatch)
    finally:
        for sig, handler in inherited.items():
            signal.signal(sig, handler)


def _interrupted_stop(
    fake_server: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance = make_server(fake_server, tmp_path)
    instance.pid_path = tmp_path / "pid"
    instance.start()
    _, child = (int(x) for x in fake_server["pids"].read_text().split())
    real = server._terminate_group

    def interrupted(process: Any) -> None:
        os.kill(os.getpid(), signal.SIGINT)  # a second Ctrl+C in the middle of stop()
        os.kill(os.getpid(), signal.SIGTERM)
        real(process)

    monkeypatch.setattr(server, "_terminate_group", interrupted)
    instance.stop()  # raises nothing
    assert_gone(child)
    assert not instance.pid_path.exists() and instance._log is None
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_the_log_is_kept_in_the_given_place_and_trimmed(
    fake_server: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server, "LOG_MAX", 20_000)
    monkeypatch.setattr(server, "LOG_KEEP", 5_000)
    instance = make_server(fake_server, tmp_path)
    instance.start()
    try:
        with (tmp_path / "server.log").open("ab") as extra:
            extra.write(b"x" * 50_000 + b"THE-END\n")
        instance.check()
        size = (tmp_path / "server.log").stat().st_size
        assert size <= 6_000 and b"THE-END" in (tmp_path / "server.log").read_bytes()
    finally:
        instance.stop()


def test_pidfile_holds_pid_and_start_time_and_goes_away(
    fake_server: dict[str, Path],
    tmp_path: Path,
) -> None:
    instance = make_server(fake_server, tmp_path)
    instance.pid_path = tmp_path / "vlm-server.pid"
    instance.start()
    pid, started = instance.pid_path.read_text().split()
    assert int(pid) == int(fake_server["pids"].read_text().split()[0])
    assert started == server.process_start_time(int(pid))
    instance.stop()
    assert not instance.pid_path.exists()


def test_the_server_dies_with_nightlab_even_after_sigkill(
    fake_server: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = (
        "import os, signal, sys\n"
        "from pathlib import Path\n"
        "from nightlab.vlm import LlamaServer, VlmSettings\n"
        "s = LlamaServer(VlmSettings(), Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))\n"
        "s.start()\n"
        "os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    subprocess.run(
        [sys.executable, "-c", code, str(fake_server["model"]), str(fake_server["mmproj"]),
         str(tmp_path / "parent.log")],
        check=False, timeout=60, env=os.environ.copy(),
    )  # fmt: skip
    parent, child = (int(x) for x in fake_server["pids"].read_text().split())
    assert_gone(parent, timeout=6)
    os.kill(child, signal.SIGKILL) if alive(child) else None


def test_preexec_is_skipped_off_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    assert server.pdeathsig_preexec() is not None
    monkeypatch.setattr(sys, "platform", "darwin")
    assert server.pdeathsig_preexec() is None


# ---------------------------------------------------------------- no usable GPU
def test_a_server_without_a_usable_gpu_is_stopped_with_the_fixes(
    fake_server: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_NO_GPU", "1")
    instance = make_server(fake_server, tmp_path)
    instance.start_timeout = 10
    try:
        with pytest.raises(VlmStartError, match="no usable GPU") as failure:
            instance.start()
    finally:
        instance.stop()
    message = str(failure.value)
    assert "'render'" in message and "gpu_layers = 0" in message
    assert str(tmp_path / "server.log") in message
    assert_gone(*(int(x) for x in fake_server["pids"].read_text().split()))


def test_without_gpu_layers_the_cpu_is_on_purpose(
    fake_server: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_NO_GPU", "1")
    instance = make_server(fake_server, tmp_path, gpu_layers=0)
    instance.start_timeout = 10
    try:
        instance.start()
        instance.check()
    finally:
        instance.stop()
    assert b"no usable GPU" in (tmp_path / "server.log").read_bytes()


def test_the_missing_gpu_is_reported_without_waiting_for_the_model(
    fake_server: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_NO_GPU", "1")
    monkeypatch.setenv("FAKE_MODE", "hang")
    instance = make_server(fake_server, tmp_path)
    instance.start_timeout = 5
    try:
        with pytest.raises(VlmStartError, match="found no usable GPU"):
            instance.start()
    finally:
        instance.stop()
    assert_gone(*(int(x) for x in fake_server["pids"].read_text().split()))


def test_the_warning_about_draft_model_layers_is_not_a_missing_gpu(
    fake_server: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_NO_GPU", "draft")
    instance = make_server(fake_server, tmp_path)
    instance.start_timeout = 10
    try:
        instance.start()
    finally:
        instance.stop()
    assert b"--gpu-layers-draft option" in (tmp_path / "server.log").read_bytes()


def test_the_missing_gpu_message_names_no_log_that_is_not_kept(
    fake_server: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_NO_GPU", "1")
    instance = make_server(fake_server, tmp_path)
    instance.log_path = None  # the log is a temporary file
    instance.start_timeout = 10
    try:
        with pytest.raises(VlmStartError, match="found no usable GPU") as failure:
            instance.start()
    finally:
        instance.stop()
    assert "server log" not in str(failure.value).lower() and "None" not in str(failure.value)


def test_the_gpu_warning_of_an_earlier_start_does_not_count(
    fake_server: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_NO_GPU", "1")
    instance = make_server(fake_server, tmp_path)
    instance.start_timeout = 10
    try:
        with pytest.raises(VlmStartError, match="found no usable GPU"):
            instance.start()
        monkeypatch.delenv("FAKE_NO_GPU")
        instance.start()
    finally:
        instance.stop()


# ----------------------------------------------------------- stale server after SIGKILL
def spawn_stale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Path]:
    install_llama_server(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_ARGS", str(tmp_path / "a"))
    monkeypatch.setenv("FAKE_PID_FILE", str(tmp_path / "p"))
    port = server.free_port()
    process = subprocess.Popen(
        ["llama-server", "-m", "/x/model.gguf", "--host", "127.0.0.1", "--port", str(port)],
        start_new_session=True,
    )
    for _ in range(100):
        if (tmp_path / "p").exists():
            break
        time.sleep(0.05)
    return process, tmp_path / "pid"


def gone(process: Any) -> bool:
    for _ in range(60):
        if process.poll() is not None:
            return True
        time.sleep(0.05)
    return False


def test_a_stale_server_is_killed_when_pid_and_start_time_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.test_engine import make_job

    job, _, _ = make_job(tmp_path, ["A.JPG"])
    process, _ = spawn_stale(tmp_path, monkeypatch)
    try:
        started = server.process_start_time(process.pid)
        (job.root / "vlm-server.pid").write_text(f"{process.pid} {started}\n")
        sweep_stale(job)
        assert gone(process) and not (job.root / "vlm-server.pid").exists()
    finally:
        process.kill()


def test_a_reused_pid_or_a_foreign_process_is_never_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    process, _ = spawn_stale(tmp_path, monkeypatch)
    pidfile = tmp_path / "pid"
    try:
        pidfile.write_text(f"{process.pid} 1\n")  # wrong start time
        assert server.kill_stale_server(pidfile) is False
        other = subprocess.Popen(["sleep", "30"], start_new_session=True)
        try:
            pidfile.write_text(f"{other.pid} {server.process_start_time(other.pid)}\n")
            assert server.kill_stale_server(pidfile) is False  # not a llama-server
            assert other.poll() is None
        finally:
            other.kill()
        pidfile.write_text("garbage")
        assert server.kill_stale_server(pidfile) is False and not pidfile.exists()
        assert process.poll() is None
    finally:
        process.kill()


def test_the_runtime_places_log_and_pidfile_in_the_job_folder(tmp_path: Path) -> None:
    class Spy(FakeServer):
        log_path = None
        pid_path = None

    spy = Spy(FakeTransport([GOOD]))
    runtime = vlm.VlmRuntime(
        VlmSettings(), cache_dir=None, report=vlm.VlmReport(),
        server_factory=lambda settings: spy, state_dir=tmp_path,
    )  # fmt: skip
    runtime.ask(request())
    assert spy.log_path == tmp_path / "vlm-server.log"
    assert spy.pid_path == tmp_path / "vlm-server.pid"
    assert json.dumps(str(tmp_path))

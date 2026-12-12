"""The llama-server process: arguments, health wait, shutdown, external endpoint."""

import os
import socket
import threading
import time
from pathlib import Path

import pytest

from nightlab import vlm
from nightlab.vlm import (
    HttpTransport,
    LlamaServer,
    VlmError,
    VlmSettings,
    VlmStartError,
    VlmTimeoutError,
    VlmTransportError,
    external_server,
)
from tests.conftest import FAKE_ANSWER


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def make_server(paths: dict[str, Path], tmp_path: Path, **settings: object) -> LlamaServer:
    return LlamaServer(
        VlmSettings(**settings),  # type: ignore[arg-type]
        model=paths["model"],
        mmproj=paths["mmproj"],
        log_path=tmp_path / "server.log",
        start_timeout=20,
    )


def test_arguments_bind_to_loopback_and_use_the_settings(
    fake_server: dict[str, Path], tmp_path: Path
) -> None:
    server = make_server(fake_server, tmp_path, gpu_layers=12, context=4096, threads=3)
    try:
        server.start()
        args = fake_server["args"].read_text().split("\n")
    finally:
        server.stop()
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert int(args[args.index("--port") + 1]) > 0
    assert args[args.index("-m") + 1] == str(fake_server["model"])
    assert args[args.index("--mmproj") + 1] == str(fake_server["mmproj"])
    assert args[args.index("-ngl") + 1] == "12"
    assert args[args.index("-c") + 1] == "4096"
    assert args[args.index("-t") + 1] == "3"
    assert "--no-webui" in args
    assert args[args.index("-np") + 1] == "1"


def test_waits_for_health_and_serves_requests(
    fake_server: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MODE", "slow")
    server = make_server(fake_server, tmp_path)
    try:
        transport = server.start()
        reply = transport.chat({"messages": []}, timeout=10)
    finally:
        server.stop()
    assert reply["choices"][0]["message"]["content"] == FAKE_ANSWER


def test_stop_kills_the_whole_process_group(fake_server: dict[str, Path], tmp_path: Path) -> None:
    server = make_server(fake_server, tmp_path)
    server.start()
    parent, child = (int(x) for x in fake_server["pids"].read_text().split())
    assert alive(parent) and alive(child)
    server.stop()
    for _ in range(50):
        if not alive(child):
            break
        time.sleep(0.05)
    assert not alive(child)
    server.stop()  # idempotent


def test_a_server_that_dies_gives_a_clear_error_with_its_log(
    fake_server: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MODE", "die")
    server = make_server(fake_server, tmp_path)
    with pytest.raises(VlmStartError, match=r"exited.*failed to load model"):
        server.start()


def test_a_server_that_never_becomes_healthy_times_out_and_is_killed(
    fake_server: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MODE", "hang")
    server = LlamaServer(
        VlmSettings(),
        model=fake_server["model"],
        mmproj=fake_server["mmproj"],
        log_path=tmp_path / "server.log",
        start_timeout=1.0,
    )
    with pytest.raises(VlmStartError, match="did not become ready"):
        server.start()
    _parent, child = (int(x) for x in fake_server["pids"].read_text().split())
    time.sleep(0.2)
    assert not alive(child)


def test_a_missing_program_is_a_start_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    server = LlamaServer(
        VlmSettings(), model=tmp_path / "m", mmproj=tmp_path / "p", log_path=tmp_path / "log"
    )
    with pytest.raises(VlmStartError, match="llama-server"):
        server.start()


def test_the_server_is_not_started_through_a_shell(
    fake_server: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    seen: dict[str, object] = {}
    real = subprocess.Popen

    def spy(args, **kwargs):  # type: ignore[no-untyped-def]
        seen["args"], seen["shell"], seen["session"] = (
            args,
            kwargs.get("shell"),
            kwargs.get("start_new_session"),
        )
        return real(args, **kwargs)

    monkeypatch.setattr(vlm.server.subprocess, "Popen", spy)
    server = make_server(fake_server, tmp_path)
    try:
        server.start()
    finally:
        server.stop()
    assert isinstance(seen["args"], list) and not seen["shell"] and seen["session"] is True


def test_http_errors_and_timeouts_are_classified(
    fake_server: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MODE", "http500")
    server = make_server(fake_server, tmp_path)
    try:
        transport = server.start()
        with pytest.raises(VlmTransportError, match=r"500.*fake failure"):
            transport.chat({"messages": []}, timeout=10)
    finally:
        server.stop()
    dead = HttpTransport("http://127.0.0.1:9")  # nothing listens there
    with pytest.raises(VlmTransportError):
        dead.chat({"messages": []}, timeout=2)


def test_slow_answers_raise_the_timeout_error() -> None:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    held: list[socket.socket] = []
    thread = threading.Thread(target=lambda: held.append(listener.accept()[0]), daemon=True)
    thread.start()
    try:
        with pytest.raises(VlmTimeoutError):
            HttpTransport(f"http://127.0.0.1:{port}").chat({"messages": []}, timeout=0.5)
    finally:
        thread.join(2)
        for sock in held:
            sock.close()
        listener.close()


def _trickling_server(parts: int, pause: float) -> tuple[int, threading.Thread, list[socket.socket]]:
    """A server that sends its answer in `parts` pieces, `pause` seconds apart."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port: int = listener.getsockname()[1]
    held: list[socket.socket] = []

    def serve() -> None:
        try:
            conn, _ = listener.accept()
        except OSError:
            return
        held.append(conn)
        try:
            conn.recv(65536)
            body = b'{"choices": [{"message": {"content": "{}"}}]}'
            conn.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n"
            )
            for index in range(parts):
                conn.sendall(body[index * 10 : (index + 1) * 10])
                time.sleep(pause)
        except OSError:  # the client gave up first: that is the point of the test
            pass

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return port, thread, held


def test_a_server_that_trickles_the_answer_cannot_hold_the_run() -> None:
    """The timeout is the limit of the whole exchange, not of one read."""
    port, thread, held = _trickling_server(parts=20, pause=0.3)
    try:
        with pytest.raises(VlmTimeoutError):
            HttpTransport(f"http://127.0.0.1:{port}").chat({"messages": []}, timeout=1.0)
    finally:
        thread.join(3)
        for sock in held:
            sock.close()


def test_a_reply_that_is_cut_short_is_not_believed() -> None:
    """The server announces more bytes than it sends: the answer is refused."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port: int = listener.getsockname()[1]
    held: list[socket.socket] = []

    def serve() -> None:
        conn, _ = listener.accept()
        held.append(conn)
        conn.recv(65536)
        body = b'{"choices": [{"message": {"content": "{}"}}]}'
        conn.sendall(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            b"Content-Length: " + str(len(body) + 100).encode() + b"\r\n\r\n"
        )
        conn.sendall(body)
        conn.shutdown(socket.SHUT_WR)  # a clean end of the answer, but too short

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        with pytest.raises(VlmTransportError, match="cut short"):
            HttpTransport(f"http://127.0.0.1:{port}").chat({"messages": []}, timeout=5)
    finally:
        thread.join(2)
        for sock in held:
            sock.close()
        listener.close()


def test_the_transport_ignores_proxy_variables(
    fake_server: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    server = make_server(fake_server, tmp_path)
    try:
        transport = server.start()
        assert transport.chat({"messages": []}, timeout=10)["choices"]
    finally:
        server.stop()


def test_external_endpoint_is_used_without_starting_a_process(
    fake_server: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = make_server(fake_server, tmp_path)
    runner.start()
    monkeypatch.setenv("EXT_KEY", Path(str(fake_server["args"]) + ".key").read_text())
    try:
        port = int(
            fake_server["args"]
            .read_text()
            .split("\n")[fake_server["args"].read_text().split("\n").index("--port") + 1]
        )
        before = fake_server["pids"].read_text()
        external = external_server(
            f"http://127.0.0.1:{port}", start_timeout=5, api_key_env="EXT_KEY"
        )
        transport = external.start()
        assert transport.chat({"messages": []}, timeout=10)["choices"]
        external.stop()  # leaves the server alone
        assert alive(int(before.split()[0]))
    finally:
        runner.stop()


def test_external_endpoint_that_is_not_answering_is_a_start_error() -> None:
    external = external_server("http://127.0.0.1:9", start_timeout=0.5)
    with pytest.raises(VlmStartError, match=r"127\.0\.0\.1:9"):
        external.start()


def _health_server(
    unready_polls: int,
) -> tuple[int, threading.Thread, list[socket.socket], socket.socket]:
    """A server whose `/health` answers 503 a few times before it is ready."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port: int = listener.getsockname()[1]
    held: list[socket.socket] = []
    polls = {"n": 0}

    def serve() -> None:
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            held.append(conn)
            try:
                request = conn.recv(65536)
                if not request:
                    return
                polls["n"] += 1
                code = 503 if polls["n"] <= unready_polls else 200
                body = b'{"status": "ok"}'
                conn.sendall(
                    f"HTTP/1.1 {code} X\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n\r\n".encode() + body
                )
            except OSError:
                pass
            finally:
                conn.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return port, thread, held, listener


def test_the_external_endpoint_is_waited_for_until_it_is_ready() -> None:
    """A server that is still loading its model must not be given up on too early."""
    port, thread, held, listener = _health_server(unready_polls=3)
    try:
        external = external_server(f"http://127.0.0.1:{port}", start_timeout=20)
        assert external.start() is not None
    finally:
        thread.join(2)
        for sock in held:
            sock.close()
        listener.close()


def test_an_external_endpoint_that_never_becomes_ready_is_given_up_on() -> None:
    port, thread, held, listener = _health_server(unready_polls=10_000)
    try:
        external = external_server(f"http://127.0.0.1:{port}", start_timeout=0.5)
        with pytest.raises(VlmStartError, match="no VLM server is ready"):
            external.start()
    finally:
        thread.join(2)
        for sock in held:
            sock.close()
        listener.close()



def test_an_external_endpoint_may_take_a_long_time_to_load() -> None:
    """A server that loads a model for minutes must not be refused after half a minute."""
    assert external_server("http://127.0.0.1:9").start_timeout >= 600


def test_the_health_check_of_an_external_endpoint_carries_the_key(
    fake_server: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server that wants the key on every request must not be called without it."""
    runner = make_server(fake_server, tmp_path)
    runner.start()
    try:
        port = int(
            fake_server["args"]
            .read_text()
            .split("\n")[fake_server["args"].read_text().split("\n").index("--port") + 1]
        )
        key = Path(str(fake_server["args"]) + ".key").read_text()
        monkeypatch.setenv("EXT_KEY", key)
        external = external_server(
            f"http://127.0.0.1:{port}", start_timeout=10, api_key_env="EXT_KEY"
        )
        assert external.start() is not None
    finally:
        runner.stop()


def test_an_external_endpoint_without_the_key_is_not_used(
    fake_server: dict[str, Path], tmp_path: Path
) -> None:
    """Without the key the server refuses the health check: the run must say so."""
    runner = make_server(fake_server, tmp_path)
    runner.start()
    try:
        port = int(
            fake_server["args"]
            .read_text()
            .split("\n")[fake_server["args"].read_text().split("\n").index("--port") + 1]
        )
        external = external_server(f"http://127.0.0.1:{port}", start_timeout=1)
        with pytest.raises(VlmStartError, match="no VLM server is ready"):
            external.start()
    finally:
        runner.stop()


def test_default_server_factory_uses_the_endpoint_setting() -> None:
    server = vlm.default_server_factory(VlmSettings(endpoint="http://127.0.0.1:9"))
    assert not isinstance(server, LlamaServer)


def test_the_start_timeout_of_the_configuration_reaches_the_external_server() -> None:
    server = vlm.default_server_factory(
        VlmSettings(endpoint="http://127.0.0.1:9", start_timeout=42)
    )
    assert getattr(server, "start_timeout") == 42


def test_vlm_error_hierarchy() -> None:
    assert issubclass(VlmStartError, VlmError)
    assert issubclass(VlmTimeoutError, VlmTransportError)


def test_the_ubatch_is_passed_to_the_server(fake_server: dict[str, Path], tmp_path: Path) -> None:
    server = make_server(fake_server, tmp_path, ubatch=64)
    try:
        server.start()
        args = fake_server["args"].read_text().split("\n")
    finally:
        server.stop()
    assert args[args.index("-ub") + 1] == "64"


def test_without_a_ubatch_the_option_is_not_passed(
    fake_server: dict[str, Path], tmp_path: Path
) -> None:
    server = make_server(fake_server, tmp_path)
    try:
        server.start()
        args = fake_server["args"].read_text().split("\n")
    finally:
        server.stop()
    assert "-ub" not in args


def test_an_old_server_without_the_ubatch_option_is_still_started(
    fake_server: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build that does not know the option must not refuse to start."""
    monkeypatch.setenv("FAKE_NO_UBATCH", "1")
    server = make_server(fake_server, tmp_path, ubatch=64)
    try:
        server.start()
        args = fake_server["args"].read_text().split("\n")
    finally:
        server.stop()
    assert "-ub" not in args

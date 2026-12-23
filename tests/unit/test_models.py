"""Model cache, catalogue and the (injected) downloader."""

import hashlib
import http.client
import io
import os
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nightlab import models
from nightlab.models import ModelError, ModelSpec, ensure_model, is_cached, model_path

PAYLOAD = b"0123456789" * 100


def make_spec(payload: bytes = PAYLOAD, url: str | None = None, name: str = "demo") -> ModelSpec:
    return ModelSpec(
        name=name,
        url=url or f"https://models.example.org/files/{name}.onnx",
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
        license="MIT",
        license_url="https://example.org/license",
        source="https://example.org",
    )


class FakeResponse:
    def __init__(self, data: bytes, url: str) -> None:
        self._buf = io.BytesIO(data)
        self._url = url
        self.closed = False
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        chunk = self._buf.read(size)
        self.bytes_read += len(chunk)
        return chunk

    def geturl(self) -> str:
        return self._url

    def close(self) -> None:
        self.closed = True


class FakeFetch:
    def __init__(self, data: bytes = PAYLOAD, final_url: str | None = None) -> None:
        self.data = data
        self.final_url = final_url
        self.calls: list[tuple[str, float]] = []
        self.responses: list[FakeResponse] = []

    def __call__(self, url: str, timeout: float) -> FakeResponse:
        self.calls.append((url, timeout))
        response = FakeResponse(self.data, self.final_url or url)
        self.responses.append(response)
        return response


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "cache"
    monkeypatch.setenv("NIGHTLAB_MODELS_DIR", str(path))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    return path


def leftovers(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.rglob("*") if p.name.startswith(".tmp"))


# ------------------------------------------------------------------ cache location
def test_models_dir_prefers_explicit_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert models.models_dir() == tmp_path / "cache"


def test_models_dir_falls_back_to_xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NIGHTLAB_MODELS_DIR")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert models.models_dir() == tmp_path / "xdg" / "nightlab" / "models"


def test_models_dir_falls_back_to_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NIGHTLAB_MODELS_DIR")
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert models.models_dir() == tmp_path / "home" / ".cache" / "nightlab" / "models"


def test_model_path_uses_name_and_url_basename(cache: Path) -> None:
    spec = make_spec(url="https://models.example.org/a/b/weights-v2.onnx?download=1")
    assert model_path(spec) == cache / "demo" / "weights-v2.onnx"


# --------------------------------------------------------------------- downloading
def test_download_verifies_and_publishes_atomically(cache: Path) -> None:
    spec = make_spec()
    seen_during: list[bool] = []

    class Spy(FakeFetch):
        def __call__(self, url: str, timeout: float) -> FakeResponse:
            response = super().__call__(url, timeout)
            original = response.read

            def read(size: int = -1) -> bytes:
                seen_during.append(model_path(spec).exists())
                return original(size)

            response.read = read  # type: ignore[method-assign]
            return response

    fetch = Spy()
    path = ensure_model(spec, fetch=fetch)
    assert path == model_path(spec) and path.read_bytes() == PAYLOAD
    assert seen_during and not any(seen_during)  # the final name appears only when complete
    assert leftovers(cache) == []
    assert fetch.responses[0].closed
    assert is_cached(spec)


def test_download_passes_timeout_to_fetch() -> None:
    fetch = FakeFetch()
    ensure_model(make_spec(), fetch=fetch, timeout=7.5)
    assert fetch.calls[0][1] == 7.5


def test_checksum_mismatch_is_an_error_and_leaves_nothing(cache: Path) -> None:
    spec = make_spec()
    with pytest.raises(ModelError, match="checksum"):
        ensure_model(spec, fetch=FakeFetch(data=b"x" * len(PAYLOAD)))
    assert not model_path(spec).exists()
    assert leftovers(cache) == []


def test_size_limit_stops_the_download(cache: Path) -> None:
    spec = make_spec()
    big = b"z" * (1 << 20)
    fetch = FakeFetch(data=big)
    with pytest.raises(ModelError, match="size"):
        ensure_model(spec, fetch=fetch)
    assert fetch.responses[0].bytes_read < len(big)
    assert not model_path(spec).exists()
    assert leftovers(cache) == []


def test_size_limit_allows_ten_percent_headroom() -> None:
    payload = b"a" * 1000
    spec = ModelSpec(**{**make_spec(payload).__dict__, "size": 950})  # 950 * 1.1 = 1045 >= 1000
    assert ensure_model(spec, fetch=FakeFetch(data=payload)).read_bytes() == payload


@pytest.mark.parametrize(
    "url", ["http://models.example.org/m.onnx", "ftp://x/m", "file:///etc/passwd"]
)
def test_initial_url_must_be_https(url: str) -> None:
    fetch = FakeFetch()
    spec = make_spec()
    object.__setattr__(spec, "url", url)  # bypass the construction check: defence in depth
    with pytest.raises(ModelError, match="https"):
        ensure_model(spec, fetch=fetch)
    assert fetch.calls == []
    with pytest.raises(ValueError, match="https"):
        make_spec(url=url)


def test_redirect_to_http_is_rejected(cache: Path) -> None:
    fetch = FakeFetch(final_url="http://mirror.example.org/m.onnx")
    with pytest.raises(ModelError, match="https"):
        ensure_model(make_spec(), fetch=fetch)
    assert fetch.responses[0].closed and fetch.responses[0].bytes_read == 0
    assert leftovers(cache) == []


def test_default_fetch_refuses_redirects_to_http() -> None:
    handler = models.HttpsOnlyRedirectHandler()
    request = urllib.request.Request("https://models.example.org/m.onnx")
    with pytest.raises(ModelError, match="https"):
        handler.redirect_request(request, io.BytesIO(), 302, "Found", {}, "http://evil.example/m")  # type: ignore[arg-type]
    redirected = handler.redirect_request(
        request,
        io.BytesIO(),
        302,
        "Found",
        {},
        "https://cdn.example.org/m",  # type: ignore[arg-type]
    )
    assert redirected is not None and redirected.full_url == "https://cdn.example.org/m"


def test_network_errors_become_model_errors(cache: Path) -> None:
    def failing(url: str, timeout: float) -> Any:
        raise OSError("connection refused")

    with pytest.raises(ModelError, match="connection refused"):
        ensure_model(make_spec(), fetch=failing)
    assert leftovers(cache) == []


def test_read_error_midway_leaves_no_temp_file(cache: Path) -> None:
    class Broken(FakeResponse):
        def read(self, size: int = -1) -> bytes:
            raise TimeoutError("read timed out")

    def fetch(url: str, timeout: float) -> Any:
        return Broken(PAYLOAD, url)

    with pytest.raises(ModelError, match="timed out"):
        ensure_model(make_spec(), fetch=fetch)
    assert leftovers(cache) == []


def test_cached_model_is_not_fetched_again() -> None:
    spec = make_spec()
    ensure_model(spec, fetch=FakeFetch())
    fetch = FakeFetch()
    assert ensure_model(spec, fetch=fetch) == model_path(spec)
    assert fetch.calls == []


def test_corrupted_cache_file_is_downloaded_again() -> None:
    spec = make_spec()
    path = model_path(spec)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"broken")
    assert not is_cached(spec)
    fetch = FakeFetch()
    ensure_model(spec, fetch=fetch)
    assert len(fetch.calls) == 1 and path.read_bytes() == PAYLOAD


def test_concurrent_downloads_wait_for_the_lock_and_reuse_the_result() -> None:
    spec = make_spec()
    entered = threading.Event()
    release = threading.Event()

    def slow_fetch(url: str, timeout: float) -> FakeResponse:
        entered.set()
        assert release.wait(5)
        return FakeResponse(PAYLOAD, url)

    first = threading.Thread(target=ensure_model, args=(spec,), kwargs={"fetch": slow_fetch})
    first.start()
    assert entered.wait(5)
    second_fetch = FakeFetch()
    second = threading.Thread(target=ensure_model, args=(spec,), kwargs={"fetch": second_fetch})
    second.start()
    second.join(0.3)
    assert second.is_alive()  # waiting for the lock
    release.set()
    first.join(5)
    second.join(5)
    assert not first.is_alive() and not second.is_alive()
    assert second_fetch.calls == []
    assert model_path(spec).read_bytes() == PAYLOAD


def test_lock_timeout_is_an_error() -> None:
    spec = make_spec()
    entered = threading.Event()
    release = threading.Event()

    def slow_fetch(url: str, timeout: float) -> FakeResponse:
        entered.set()
        assert release.wait(5)
        return FakeResponse(PAYLOAD, url)

    first = threading.Thread(target=ensure_model, args=(spec,), kwargs={"fetch": slow_fetch})
    first.start()
    assert entered.wait(5)
    try:
        with pytest.raises(ModelError, match="another process"):
            ensure_model(spec, fetch=FakeFetch(), lock_timeout=0.2)
    finally:
        release.set()
        first.join(5)


# ----------------------------------------------------------------------- catalogue
class FakeEntryPoint:
    def __init__(self, name: str, loader: Callable[[], Any]) -> None:
        self.name = name
        self._loader = loader

    def load(self) -> Any:
        return self._loader()


def test_catalogue_contains_builtins_and_plugin_models(monkeypatch: pytest.MonkeyPatch) -> None:
    builtin = make_spec(name="builtin")
    plugin_one = make_spec(name="plugin-one")
    plugin_two = make_spec(name="plugin-two")
    monkeypatch.setattr(models, "BUILTIN_MODELS", (builtin,))
    points = [
        FakeEntryPoint("one", lambda: plugin_one),
        FakeEntryPoint("many", lambda: [plugin_two]),
    ]
    monkeypatch.setattr(models, "entry_points", lambda group: points)
    warnings: list[str] = []
    catalogue = models.load_catalogue(warnings)
    assert sorted(catalogue) == ["builtin", "plugin-one", "plugin-two"]
    assert warnings == []


def test_catalogue_reports_broken_and_duplicate_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    builtin = make_spec(name="builtin")
    monkeypatch.setattr(models, "BUILTIN_MODELS", (builtin,))

    def boom() -> Any:
        raise RuntimeError("cannot import")

    points = [
        FakeEntryPoint("broken", boom),
        FakeEntryPoint("dup", lambda: make_spec(name="builtin", url="https://other.example/x")),
        FakeEntryPoint("junk", lambda: 42),
    ]
    monkeypatch.setattr(models, "entry_points", lambda group: points)
    warnings: list[str] = []
    catalogue = models.load_catalogue(warnings)
    assert list(catalogue) == ["builtin"] and catalogue["builtin"] is builtin
    assert len(warnings) == 3
    assert any("broken" in w for w in warnings) and any("builtin" in w for w in warnings)


def test_builtin_catalogue_entries_are_well_formed() -> None:
    for spec in models.BUILTIN_MODELS:
        assert spec.url.startswith("https://") and len(spec.sha256) == 64 and spec.size > 0


def test_offline_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NIGHTLAB_OFFLINE", raising=False)
    assert models.is_offline(False) is False and models.is_offline(True) is True
    monkeypatch.setenv("NIGHTLAB_OFFLINE", "1")
    assert models.is_offline(False) is True
    monkeypatch.setenv("NIGHTLAB_OFFLINE", "")
    assert models.is_offline(False) is False


@pytest.mark.parametrize("name", ["../evil", "a/b", ".hidden", ""])
def test_unsafe_model_names_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="name"):
        make_spec(name=name)
    spec = make_spec()
    object.__setattr__(spec, "name", name)  # bypass the construction check
    fetch = FakeFetch()
    with pytest.raises(ModelError, match="unsafe"):
        ensure_model(spec, fetch=fetch)
    assert fetch.calls == []


@pytest.mark.parametrize(
    "error",
    [
        http.client.IncompleteRead(b"partial", 10),
        http.client.BadStatusLine("garbage"),
        http.client.RemoteDisconnected("closed"),
    ],
)
def test_http_protocol_errors_become_model_errors(cache: Path, error: Exception) -> None:
    class Broken(FakeResponse):
        def read(self, size: int = -1) -> bytes:
            raise error

    def reading_fails(url: str, timeout: float) -> Any:
        return Broken(PAYLOAD, url)

    def opening_fails(url: str, timeout: float) -> Any:
        raise error

    for fetch in (reading_fails, opening_fails):
        with pytest.raises(ModelError, match="downloading model"):
            ensure_model(make_spec(), fetch=fetch)
    assert leftovers(cache) == []


# ---------------------------------------------------------------- spec validation
def test_model_spec_validation() -> None:
    good = make_spec()
    assert ModelSpec(**{**good.__dict__, "sha256": good.sha256.upper()}).sha256 == good.sha256
    for field, value in (
        ("sha256", "abc"),
        ("sha256", "z" * 64),
        ("size", 0),
        ("size", -5),
    ):
        with pytest.raises(ValueError, match=field):
            ModelSpec(**{**good.__dict__, field: value})


def test_catalogue_drops_invalid_plugin_specs(monkeypatch: pytest.MonkeyPatch) -> None:
    bad = make_spec(name="bad")
    object.__setattr__(bad, "name", "../escape")  # slipped past construction
    worse = make_spec(name="worse")
    object.__setattr__(worse, "sha256", "nope")
    good = make_spec(name="good")
    monkeypatch.setattr(models, "BUILTIN_MODELS", ())
    points = [FakeEntryPoint("p", lambda: [bad, worse, good])]
    monkeypatch.setattr(models, "entry_points", lambda group: points)
    warnings: list[str] = []
    assert list(models.load_catalogue(warnings)) == ["good"]
    assert len(warnings) == 2 and any("../escape" in w for w in warnings)


def test_verification_result_is_cached_per_process(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = make_spec()
    ensure_model(spec, fetch=FakeFetch())
    models._VERIFIED.clear()
    calls: list[Path] = []
    real = models.file_sha256

    def counting(path: Path) -> str:
        calls.append(path)
        return real(path)

    monkeypatch.setattr(models, "file_sha256", counting)
    assert is_cached(spec) and is_cached(spec) and is_cached(spec)
    assert len(calls) == 1
    model_path(spec).write_bytes(b"changed on disk")  # size/mtime differ: verified again
    assert not is_cached(spec)
    assert len(calls) == 2


def test_a_replaced_model_file_with_the_same_size_and_time_is_verified_again() -> None:
    spec = make_spec()
    ensure_model(spec, fetch=FakeFetch())
    path = model_path(spec)
    assert is_cached(spec)
    old = path.stat()
    bad = path.with_name("replacement.tmp")
    bad.write_bytes(b"x" * len(PAYLOAD))  # same size, different content
    os.replace(bad, path)  # a new inode
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))  # the old time put back
    new = path.stat()
    assert (new.st_size, new.st_mtime_ns) == (old.st_size, old.st_mtime_ns)
    assert new.st_ino != old.st_ino
    assert not is_cached(spec)


# ------------------------------------------------------------ downloader hardening
def test_relative_xdg_cache_home_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NIGHTLAB_MODELS_DIR")
    monkeypatch.setenv("XDG_CACHE_HOME", "relative/cache")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert models.models_dir() == tmp_path / "home" / ".cache" / "nightlab" / "models"


def test_overall_deadline_stops_a_trickling_download(cache: Path) -> None:
    import time

    class Trickle(FakeResponse):
        def read(self, size: int = -1) -> bytes:
            time.sleep(0.02)
            return super().read(10)

    def fetch(url: str, timeout: float) -> Any:
        return Trickle(PAYLOAD, url)

    with pytest.raises(ModelError, match="deadline"):
        ensure_model(make_spec(), fetch=fetch, deadline=0.1)
    assert leftovers(cache) == []


def test_default_deadline_scales_with_size_within_bounds() -> None:
    assert models.download_deadline(1) == models.MIN_DEADLINE
    assert models.download_deadline(10**12) == models.MAX_DEADLINE
    assert models.MIN_DEADLINE < models.download_deadline(200_000_000) < models.MAX_DEADLINE


def test_response_is_closed_even_if_the_temp_file_cannot_be_created(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fetch = FakeFetch()

    def no_temp(*args: object, **kwargs: object) -> Any:
        raise OSError("disk full")

    monkeypatch.setattr(models.tempfile, "mkstemp", no_temp)
    with pytest.raises(ModelError, match="disk full"):
        ensure_model(make_spec(), fetch=fetch)
    assert all(r.closed for r in fetch.responses)


def test_progress_is_logged_for_large_models(caplog: pytest.LogCaptureFixture) -> None:
    payload = b"\0" * (6 * 1024 * 1024)
    spec = make_spec(payload)
    with caplog.at_level("INFO", logger="nightlab.models"):
        ensure_model(spec, fetch=FakeFetch(data=payload))
    assert any("%" in r.getMessage() for r in caplog.records)


def test_https_only_redirects_through_the_real_opener() -> None:
    import email.message
    import urllib.response

    class RedirectingHttps(urllib.request.HTTPSHandler):
        def __init__(self, location: str) -> None:
            super().__init__()
            self.location = location

        def https_open(self, req: urllib.request.Request) -> Any:
            headers = email.message.Message()
            headers["Location"] = self.location
            response = urllib.response.addinfourl(io.BytesIO(b""), headers, req.full_url, 302)
            response.msg = "Found"  # type: ignore[attr-defined]
            return response

    with pytest.raises(ModelError, match="https"):
        models.default_fetch(
            "https://models.example.org/m.onnx",
            5,
            extra_handlers=[RedirectingHttps("http://evil.example/m.onnx")],
        )


# --------------------------------------------------- slow-drip servers and permissions
def test_reads_are_small_and_the_socket_timeout_follows_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": 1000.0}
    monkeypatch.setattr(models.time, "monotonic", lambda: clock["now"])
    sizes: list[int] = []
    timeouts: list[float] = []

    class Slow(FakeResponse):
        def set_timeout(self, seconds: float) -> None:
            timeouts.append(seconds)

        def read(self, size: int = -1) -> bytes:
            sizes.append(size)
            clock["now"] += 10.0  # every read takes ten seconds
            return super().read(100)

    def fetch(url: str, timeout: float) -> Any:
        return Slow(PAYLOAD, url)

    with pytest.raises(ModelError, match="deadline"):
        ensure_model(make_spec(), fetch=fetch, timeout=30.0, deadline=35.0)
    assert sizes and max(sizes) <= 8192
    assert timeouts[0] == 30.0 and timeouts[1] == 25.0  # min(timeout, remaining)
    assert all(t > 0 for t in timeouts)


def test_default_fetch_response_can_change_its_socket_timeout() -> None:
    class Sock:
        value = 0.0

        def settimeout(self, seconds: float) -> None:
            self.value = seconds

    sock = Sock()
    raw = SimpleNamespace(_sock=sock)
    inner = SimpleNamespace(fp=SimpleNamespace(raw=raw), geturl=lambda: "https://x/y")
    wrapped = models._UrllibResponse(inner)  # type: ignore[arg-type]
    wrapped.set_timeout(4.5)
    assert sock.value == 4.5
    models._UrllibResponse(SimpleNamespace()).set_timeout(1.0)  # type: ignore[arg-type]


def test_cache_directories_and_lock_are_private(cache: Path) -> None:
    import stat

    old = os.umask(0o022)
    try:
        spec = make_spec()
        ensure_model(spec, fetch=FakeFetch())
    finally:
        os.umask(old)
    assert stat.S_IMODE(cache.stat().st_mode) == 0o700
    assert stat.S_IMODE(model_path(spec).parent.stat().st_mode) == 0o700
    assert stat.S_IMODE((model_path(spec).parent / ".lock").stat().st_mode) == 0o600

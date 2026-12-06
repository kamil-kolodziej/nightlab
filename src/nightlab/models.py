"""Model catalogue, cache and downloads."""

import contextlib
import fcntl
import hashlib
import http.client
import logging
import os
import re
import tempfile
import time
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http.client import HTTPMessage
from importlib.metadata import entry_points
from pathlib import Path
from typing import IO, Any, Protocol
from urllib.parse import urlsplit

from nightlab.tools.base import umask_mode

log = logging.getLogger(__name__)

MODELS_DIR_ENV = "NIGHTLAB_MODELS_DIR"
OFFLINE_ENV = "NIGHTLAB_OFFLINE"
ENTRY_POINT_GROUP = "nightlab.models"
#: Small reads, so the per-read timeout and the overall deadline are checked often.
CHUNK_SIZE = 8 * 1024
SIZE_HEADROOM = 1.1
DEFAULT_TIMEOUT = 30.0
DEFAULT_LOCK_TIMEOUT = 600.0
#: Wall-clock limit of one download: size at this assumed minimum speed, within bounds.
MIN_SPEED = 100_000  # bytes per second
MIN_DEADLINE = 60.0
MAX_DEADLINE = 3600.0
#: Models at least this large log their download progress.
PROGRESS_MIN_SIZE = 5 * 1024 * 1024

_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
#: (path, mtime_ns, size, expected sha256) of cache files verified in this process
_VERIFIED: set[tuple[str, int, int, str]] = set()


class ModelError(Exception):
    """A model could not be found, downloaded or verified."""


_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class ModelSpec:
    """A downloadable model file pinned by URL and SHA-256."""

    name: str
    url: str
    sha256: str
    size: int
    license: str
    license_url: str
    source: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "sha256", str(self.sha256).strip().lower())
        problem = spec_problem(self)
        if problem:
            raise ValueError(problem)


def spec_problem(spec: "ModelSpec") -> str | None:
    """What is wrong with a model spec, or None. Also used for specs from plugins."""
    if not isinstance(spec.name, str) or not _SAFE_NAME.fullmatch(spec.name):
        return f"model name {spec.name!r} is not a safe name (letters, digits, '.', '_', '-')"
    if not isinstance(spec.sha256, str) or not _SHA256.fullmatch(spec.sha256):
        return f"model {spec.name!r}: sha256 must be 64 hexadecimal characters"
    if not isinstance(spec.size, int) or isinstance(spec.size, bool) or spec.size <= 0:
        return f"model {spec.name!r}: size must be a positive number of bytes"
    if urlsplit(str(spec.url)).scheme.lower() != "https":
        return f"model {spec.name!r}: url must be https (got {spec.url})"
    return None


#: Models shipped in the catalogue (plugins add more through the `nightlab.models` entry points).
_APACHE = "https://www.apache.org/licenses/LICENSE-2.0"
_LANDMARKER_REPO = "https://huggingface.co/t9749/mediapipe-face-landmarker-onnx"
_LANDMARKER_REV = "5c3cc92b90fee044d05504404ed52983b3fd8eab"
_SEGFORMER_REPO = "https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512"
_NIMA_REPO = "https://huggingface.co/cromsc/nima-mobilenet-aesthetic"
_YUNET_REV = "f12e12798e8314f7c074a6656816c048dcc95b7a"
_YUNET_DIR = f"https://github.com/opencv/opencv_zoo/raw/{_YUNET_REV}/models/face_detection_yunet"
_YUNET_LICENSE = (
    f"https://github.com/opencv/opencv_zoo/blob/{_YUNET_REV}/models/face_detection_yunet/LICENSE"
)

BUILTIN_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="yunet",
        url=f"{_YUNET_DIR}/face_detection_yunet_2023mar.onnx",
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        size=232_589,
        license="MIT",
        license_url=_YUNET_LICENSE,
        source="https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet",
    ),
    ModelSpec(
        name="face-landmarks",
        url=f"{_LANDMARKER_REPO}/resolve/{_LANDMARKER_REV}/face_landmarks_detector.onnx",
        sha256="3cdfb2d9d9b3cfea1420e399e4a580b020083f91440ca68d3682bd0f2626a2e3",
        size=4_921_016,
        license="Apache-2.0 (Google MediaPipe Face Landmarker, ONNX conversion)",
        license_url=_APACHE,
        source=_LANDMARKER_REPO,
    ),
    ModelSpec(
        name="face-blendshapes",
        url=f"{_LANDMARKER_REPO}/resolve/{_LANDMARKER_REV}/face_blendshapes.onnx",
        sha256="3f2e7be8748d33766f8078f7165ab1da72aad0c90956ad56b0046eca96134715",
        size=1_883_829,
        license="Apache-2.0 (Google MediaPipe Face Landmarker, ONNX conversion)",
        license_url=_APACHE,
        source=_LANDMARKER_REPO,
    ),
    ModelSpec(
        name="segformer-b0-ade",
        url=f"{_SEGFORMER_REPO}/resolve/d3e5499fa8701ff0453ca940a8dfeae39b2f1504/onnx/model.onnx",
        sha256="3e5c18a4be395f16646438d54c42377ddc202edfa33d5eced0c9506de75c44c2",
        size=15_335_446,
        license="NVIDIA Source Code License for SegFormer (non-commercial)",
        license_url="https://github.com/NVlabs/SegFormer/blob/master/LICENSE",
        source=_SEGFORMER_REPO,
    ),
    ModelSpec(
        name="nima-mobilenet",
        url=(
            f"{_NIMA_REPO}/resolve/9884a024f1f186109a52a111a99733f5b281e6d8/"
            "nima_mobilenet_aesthetic.onnx"
        ),
        sha256="c58b0c39b5b8f752b1b0ebf10e07e48406780ce3bf9d4647f8c43898748fe69c",
        size=12_867_270,
        license="Apache-2.0 (weights by idealo; unofficial ONNX conversion)",
        license_url="https://github.com/idealo/image-quality-assessment/blob/master/LICENSE",
        source=_NIMA_REPO,
    ),
)


def models_dir() -> Path:
    """Cache directory: `$NIGHTLAB_MODELS_DIR`, else `$XDG_CACHE_HOME/nightlab/models`,
    else `~/.cache/nightlab/models`."""
    explicit = os.environ.get(MODELS_DIR_ENV)
    if explicit:
        return Path(explicit)
    xdg = os.environ.get("XDG_CACHE_HOME")
    # the XDG specification says that a relative path must be ignored
    base = Path(xdg) if xdg and os.path.isabs(xdg) else Path.home() / ".cache"
    return base / "nightlab" / "models"


def model_path(spec: ModelSpec) -> Path:
    """Where a model file lives in the cache: `<name>/<basename of the url>`."""
    basename = Path(urlsplit(spec.url).path).name or "model.bin"
    if not _SAFE_NAME.fullmatch(spec.name) or not _SAFE_NAME.fullmatch(basename):
        raise ModelError(f"model {spec.name!r}: unsafe name or file name {basename!r}")
    return models_dir() / spec.name / basename


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_cached(spec: ModelSpec) -> bool:
    """True if the model file exists and has the pinned SHA-256."""
    path = model_path(spec)
    try:
        if not path.is_file():
            return False
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size, spec.sha256)
        if key in _VERIFIED:
            return True
        if file_sha256(path) != spec.sha256:
            return False
        _VERIFIED.add(key)
        return True
    except OSError:
        return False


def require_model(name: str) -> Path:
    """Path of a cached catalogue model; never downloads (models are fetched before a run)."""
    spec = load_catalogue().get(name)
    if spec is None:
        raise ModelError(f"unknown model {name!r}")
    if not is_cached(spec):
        raise ModelError(f"model {name!r} is not downloaded; run: nightlab models download {name}")
    return model_path(spec)


def is_offline(configured: bool) -> bool:
    """Offline mode: `[models] offline = true` or a truthy `NIGHTLAB_OFFLINE`."""
    return configured or os.environ.get(OFFLINE_ENV, "").strip().lower() in _TRUE_VALUES


# --------------------------------------------------------------------- catalogue
def load_catalogue(warnings: list[str] | None = None) -> dict[str, ModelSpec]:
    """Built-in models plus those registered through the `nightlab.models` entry points.

    A plugin entry point may be a `ModelSpec` or an iterable of them. Broken plugins and
    duplicate names (the first one wins) produce a warning, never an error.
    """
    sink = warnings if warnings is not None else []
    catalogue: dict[str, ModelSpec] = {}

    def add(spec: ModelSpec, origin: str) -> None:
        problem = spec_problem(spec)
        if problem:
            message = f"model from {origin} ignored: {problem}"
            log.warning(message)
            sink.append(message)
        elif spec.name in catalogue:
            message = f"model {spec.name!r} from {origin} ignored: the name is already taken"
            log.warning(message)
            sink.append(message)
        else:
            catalogue[spec.name] = spec

    for spec in BUILTIN_MODELS:
        add(spec, "the built-in catalogue")
    for point in sorted(entry_points(group=ENTRY_POINT_GROUP), key=lambda e: e.name):
        try:
            loaded = point.load()
            specs = [loaded] if isinstance(loaded, ModelSpec) else list(loaded)
            if not all(isinstance(item, ModelSpec) for item in specs):
                raise TypeError("expected a ModelSpec or an iterable of ModelSpec")
        except Exception as exc:
            message = f"could not load model plugin {point.name!r}: {exc}"
            log.warning(message)
            sink.append(message)
            continue
        for spec in specs:
            add(spec, f"plugin {point.name!r}")
    return catalogue


# --------------------------------------------------------------------- downloading
class Response(Protocol):
    """The part of an HTTP response the downloader uses."""

    def read(self, size: int = -1, /) -> bytes: ...

    def geturl(self) -> str: ...

    def close(self) -> None: ...


class _UrllibResponse:
    """urllib response wrapper that can change the socket timeout between reads."""

    def __init__(self, response: Any) -> None:
        self._response = response

    def read(self, size: int = -1, /) -> bytes:
        data: bytes = self._response.read(size)
        return data

    def geturl(self) -> str:
        url: str = self._response.geturl()
        return url

    def close(self) -> None:
        self._response.close()

    def set_timeout(self, seconds: float) -> None:
        """Best effort: set the timeout of the underlying socket for the next read."""
        with contextlib.suppress(AttributeError):
            self._response.fp.raw._sock.settimeout(seconds)


Fetch = Callable[[str, float], Response]


class HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuses redirects to anything but https."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        if urlsplit(newurl).scheme.lower() != "https":
            raise ModelError(f"refusing redirect to a non-https URL: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def default_fetch(
    url: str, timeout: float, extra_handlers: Iterable[urllib.request.BaseHandler] = ()
) -> Response:
    """Open `url` with urllib (https only, also across redirects).

    `extra_handlers` is a seam for tests (a fake transport behind the real opener).
    """
    opener = urllib.request.build_opener(HttpsOnlyRedirectHandler, *extra_handlers)
    request = urllib.request.Request(url, headers={"User-Agent": "nightlab"})
    return _UrllibResponse(opener.open(request, timeout=timeout))


def _require_https(url: str) -> None:
    if urlsplit(url).scheme.lower() != "https":
        raise ModelError(f"only https downloads are allowed (got {url})")


@contextmanager
def _download_lock(folder: Path, timeout: float) -> Iterator[None]:
    """Exclusive lock so that concurrent callers download a model only once."""
    fd = os.open(folder / ".lock", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a") as handle:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise ModelError(
                        f"another process is downloading this model (waited {timeout:g} s)"
                    ) from exc
                time.sleep(0.05)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _private_dir(path: Path) -> None:
    """Create the cache folder and the model's folder readable by their owner only.

    Downloaded model files themselves keep umask-based permissions; they are protected by
    the private folders around them.
    """
    path.parent.parent.mkdir(parents=True, exist_ok=True)
    for folder in (path.parent, path):
        try:
            folder.mkdir(mode=0o700)
        except FileExistsError:
            continue
        os.chmod(folder, 0o700)  # mkdir's mode is filtered by the umask on some systems


def download_deadline(size: int) -> float:
    """Wall-clock limit for downloading `size` bytes: generous, but never unbounded."""
    return min(MAX_DEADLINE, max(MIN_DEADLINE, size / MIN_SPEED))


def ensure_model(
    spec: ModelSpec,
    fetch: Fetch | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    lock_timeout: float = DEFAULT_LOCK_TIMEOUT,
    deadline: float | None = None,
) -> Path:
    """Return the cached model file, downloading it first if it is missing or corrupted.

    The download is streamed into a temporary file in the cache, limited to 1.1x the pinned
    size and to a wall-clock `deadline` (default: scaled by size), verified against the
    pinned SHA-256 and then renamed atomically.
    """
    _require_https(spec.url)
    path = model_path(spec)
    if is_cached(spec):
        return path
    _private_dir(path.parent)
    with _download_lock(path.parent, lock_timeout):
        if is_cached(spec):  # another process finished while we waited
            return path
        limit = download_deadline(spec.size) if deadline is None else deadline
        try:
            _download(spec, path, fetch or default_fetch, timeout, limit)
        except ModelError:
            raise
        except (OSError, ValueError, http.client.HTTPException) as exc:
            raise ModelError(f"downloading model {spec.name!r} failed: {exc}") from exc
    return path


def _download(spec: ModelSpec, path: Path, fetch: Fetch, timeout: float, deadline: float) -> None:
    limit = int(spec.size * SIZE_HEADROOM)
    started = time.monotonic()
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out:
            response = fetch(spec.url, timeout)
            try:
                _require_https(response.geturl())
                digest = hashlib.sha256()
                total = 0
                next_report = 25
                set_timeout = getattr(response, "set_timeout", None)
                while True:
                    remaining = deadline - (time.monotonic() - started)
                    if remaining <= 0:
                        raise ModelError(
                            f"model {spec.name!r}: download did not finish within the "
                            f"deadline of {deadline:g} s; aborted"
                        )
                    if set_timeout is not None:
                        set_timeout(min(timeout, remaining))
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > limit:
                        raise ModelError(
                            f"model {spec.name!r}: download exceeds the size limit "
                            f"({limit} bytes); aborted"
                        )
                    digest.update(chunk)
                    out.write(chunk)
                    if spec.size >= PROGRESS_MIN_SIZE and total * 100 >= spec.size * next_report:
                        log.info("model %s: %d%% downloaded", spec.name, min(99, next_report))
                        next_report += 25
            finally:
                response.close()
            if digest.hexdigest() != spec.sha256:
                raise ModelError(
                    f"model {spec.name!r}: checksum mismatch (expected {spec.sha256}, "
                    f"got {digest.hexdigest()}); the file was discarded"
                )
            out.flush()
            os.fchmod(out.fileno(), umask_mode())
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

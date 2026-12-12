"""The VLM runtime: asks the model, validates answers, retries, falls back and caches."""

import base64
import hashlib
import json
import logging
import os
import tempfile
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nightlab.models import require_model
from nightlab.tools.base import umask_mode
from nightlab.vlm.errors import (
    VlmError,
    VlmStartError,
    VlmTimeoutError,
    VlmTransportError,
)
from nightlab.vlm.prompts import Prompt
from nightlab.vlm.records import VlmProblem, VlmReport, now_iso
from nightlab.vlm.safeio import read_small_file
from nightlab.vlm.schema import RANGE, STRUCTURE, validate_detailed
from nightlab.vlm.server import (
    LlamaServer,
    Server,
    Transport,
    external_server,
)
from nightlab.vlm.settings import VLM_MODELS, VlmSettings
from nightlab.vlm.text import clean_answer, clean_text

log = logging.getLogger(__name__)

#: Attempts per question: the first one and two retries.
MAX_ATTEMPTS = 3
SEED = 42
#: Questions in a row that fail only because the server does not answer: the run is stopped.
MAX_DEAD_QUESTIONS = 3
CACHE_FORMAT = 1

ServerFactory = Callable[[VlmSettings], Server]
Check = Callable[[dict[str, Any]], list[str]]


@dataclass
class VlmRequest:
    """One question to the model."""

    photo: str
    tool: str
    step: str
    prompt: Prompt
    user_text: str
    images: Sequence[bytes]
    schema: dict[str, Any]
    schema_version: int
    #: what the tool does when the model cannot answer (shown to the user)
    fallback: str
    #: extra validation beyond the schema: messages for what is wrong
    check: Check | None = None
    max_tokens: int = 700
    _key: str = field(default="", repr=False)


def default_server_factory(settings: VlmSettings) -> Server:
    """The external endpoint if one is configured, else a llama-server started by nightlab."""
    if settings.endpoint:
        return external_server(
            settings.endpoint,
            start_timeout=settings.start_timeout,
            api_key_env=settings.api_key_env,
        )
    mmproj = VLM_MODELS.get(settings.model)
    if mmproj is None:
        raise VlmStartError(f"unknown vlm model {settings.model!r}")
    try:
        model_file = require_model(settings.model)
        mmproj_file = require_model(mmproj)
    except Exception as exc:
        raise VlmStartError(str(exc)) from exc
    return LlamaServer(settings, model_file, mmproj_file)


class VlmRuntime:
    """Questions to a local vision-language model, with caching and visible failures."""

    def __init__(
        self,
        settings: VlmSettings,
        *,
        cache_dir: Path | None,
        report: VlmReport,
        server_factory: ServerFactory | None = None,
        state_dir: Path | None = None,
    ) -> None:
        self.settings = settings
        self.report = report
        self.report.model = settings.model
        self.report.external_server = bool(settings.endpoint)
        self._cache_dir = cache_dir
        self._server_factory = server_factory or default_server_factory
        self._server: Server | None = None
        self._transport: Transport | None = None
        self._start_error: VlmStartError | None = None
        self._notes: dict[str, dict[str, str]] = {}
        self._warned_cache = False
        self._state_dir = state_dir
        self._dead_questions = 0

    # ------------------------------------------------------------------- server
    def _ensure_started(self) -> Transport:
        if self._start_error is not None:
            raise self._start_error
        if self._transport is not None:
            return self._transport
        try:
            self._server = self._server_factory(self.settings)
            self._place_server_files(self._server)
            self._transport = self._server.start()
        except VlmStartError as exc:
            self._start_error = exc
            self._server = None
            raise
        self.report.server_started = now_iso()
        log.info("VLM server ready (%s)", self.settings.model)
        return self._transport

    def _place_server_files(self, server: Server) -> None:
        """Keep the server's log and pidfile in the job's `.nightlab` folder."""
        if self._state_dir is None:
            return
        if hasattr(server, "log_path") and server.log_path is None:
            server.log_path = self._state_dir / "vlm-server.log"
        if hasattr(server, "pid_path") and server.pid_path is None:
            server.pid_path = self._state_dir / "vlm-server.pid"

    def _check_server(self) -> None:
        """Before a request: a server process that has died is a problem of the whole run."""
        check = getattr(self._server, "check", None)
        if check is not None:
            check()

    def _recover_after_timeout(self) -> None:
        """A request timed out: restart a server that nightlab started, so a generation that
        never ends cannot block the only slot."""
        restart = getattr(self._server, "restart", None)
        if restart is not None:
            self._transport = restart()

    def _server_tail(self) -> str:
        tail = getattr(self._server, "log_tail", None)
        return str(tail()) if tail is not None else "no server output"

    def close(self) -> None:
        """Stop the server (if nightlab started one); safe to call more than once."""
        server, self._server, self._transport = self._server, None, None
        if server is None:
            return
        try:
            server.stop()
        except Exception as exc:
            log.warning("could not stop the VLM server cleanly: %s", exc)
        if not self.settings.endpoint:  # a server nightlab did not start is not stopped by it
            self.report.server_stopped = now_iso()

    # --------------------------------------------------------------------- ask
    def ask(self, request: VlmRequest) -> dict[str, Any] | None:
        """The model's validated answer, or None after the retries are used up.

        Every failed attempt is recorded in the report (a retry, or the final fallback).
        A server that cannot be started raises `VlmStartError` for the whole run.
        """
        key = self._cache_key(request)
        cached = self._cache_get(key, request)
        if cached is not None:
            self.report.cache_hits += 1
            return self._cleaned(cached, request, attempt=1)
        transport = self._ensure_started()
        payload = self._payload(request)
        failures = 0
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._check_server()
            transport = self._transport or transport
            self.report.requests += 1
            kind, detail = "", ""
            answer: dict[str, Any] | None = None
            try:
                reply = transport.chat(payload, self.settings.timeout)
            except VlmTimeoutError as exc:
                kind, detail = "timeout", str(exc)
                failures += 1
                self._recover_after_timeout()
            except VlmTransportError as exc:
                kind, detail = "server_error", str(exc)
                failures += 1
            else:
                answer, kind, detail = self._interpret(reply, request)
            if answer is not None:
                self._dead_questions = 0
                answer = self._cleaned(answer, request, attempt)
                self._cache_put(key, answer)
                return answer
            last = attempt == MAX_ATTEMPTS
            self._problem(
                request,
                attempt,
                kind,
                detail,
                request.fallback if last else f"retried (attempt {attempt + 1} of {MAX_ATTEMPTS})",
                fallback=last,
            )
        self._dead_questions = self._dead_questions + 1 if failures == MAX_ATTEMPTS else 0
        if self._dead_questions >= MAX_DEAD_QUESTIONS:
            raise VlmStartError(
                f"the VLM server stopped answering ({MAX_DEAD_QUESTIONS} questions in a row "
                f"failed); last server output: {self._server_tail()}"
            )
        return None

    def note_problem(
        self,
        photo: str,
        tool: str,
        step: str,
        kind: str,
        detail: str,
        action: str,
        fallback: bool = False,
        attempt: int = 1,
    ) -> None:
        """Record a problem a tool found itself (for example a proposal it had to clamp)."""
        self.report.problems.append(
            VlmProblem(photo, tool, step, attempt, kind, detail, action, fallback)
        )
        log.warning("vlm: %s/%s %s: %s -> %s", step, tool, photo, detail, action)

    def _problem(
        self, request: VlmRequest, attempt: int, kind: str, detail: str, action: str, fallback: bool
    ) -> None:
        self.note_problem(
            request.photo, request.tool, request.step, kind, detail, action, fallback, attempt
        )

    def _payload(self, request: VlmRequest) -> dict[str, Any]:
        content: list[dict[str, Any]] = [
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(image).decode()},
            }
            for image in request.images
        ]
        content.append({"type": "text", "text": request.user_text})
        return {
            "messages": [
                {"role": "system", "content": request.prompt.text},
                {"role": "user", "content": content},
            ],
            "temperature": 0,
            "seed": SEED,
            "max_tokens": request.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": request.prompt.id,
                    "strict": True,
                    "schema": request.schema,
                },
            },
        }

    def _interpret(
        self, reply: dict[str, Any], request: VlmRequest
    ) -> tuple[dict[str, Any] | None, str, str]:
        """(answer, kind, detail): the validated answer, or why the reply is unusable."""
        try:
            choice = reply["choices"][0]
            content = choice["message"]["content"]
            finish = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError):
            return None, STRUCTURE, "the reply has no message content"
        if not isinstance(content, str):
            return None, STRUCTURE, "the reply has no text content"
        if finish == "length":
            return None, STRUCTURE, "the answer was truncated (token limit reached)"
        try:
            value = json.loads(content)
        except (ValueError, RecursionError) as exc:
            return None, STRUCTURE, f"the answer is not valid JSON ({exc})"
        problems = validate_detailed(request.schema, value)
        if not problems and request.check is not None and isinstance(value, dict):
            problems = [(RANGE, message) for message in request.check(value)]
        if problems:
            kind = STRUCTURE if any(k == STRUCTURE for k, _ in problems) else RANGE
            return None, kind, "; ".join(message for _, message in problems[:4])
        if not isinstance(value, dict):
            return None, STRUCTURE, "the answer is not a JSON object"
        return value, "", ""

    def _cleaned(self, answer: dict[str, Any], request: VlmRequest, attempt: int) -> dict[str, Any]:
        """The answer without the characters that are not English.

        The prompt asks for English; a model that writes a word in another
        language (a Chinese token in a rationale) is cleaned up here and the
        change is reported (#8).
        """
        cleaned, changed = clean_answer(answer)
        if changed:
            self.note_problem(
                request.photo,
                request.tool,
                request.step,
                "foreign_text",
                "the answer has text that is not English: " + ", ".join(changed),
                "the characters that are not English were removed",
                attempt=attempt,
            )
        return cleaned

    # -------------------------------------------------------------------- cache
    def _cache_key(self, request: VlmRequest) -> str:
        material = json.dumps(
            {
                "format": CACHE_FORMAT,
                "model": self.settings.model,
                "prompt": [
                    request.prompt.id,
                    request.prompt.version,
                    hashlib.sha256(request.prompt.text.encode()).hexdigest(),
                ],
                "schema": [
                    request.schema_version,
                    hashlib.sha256(json.dumps(request.schema, sort_keys=True).encode()).hexdigest(),
                ],
                "text": request.user_text,
                "images": [hashlib.sha256(image).hexdigest() for image in request.images],
            },
            sort_keys=True,
        )
        return hashlib.sha256(material.encode()).hexdigest()

    def _cache_folder(self, create: bool = False) -> Path | None:
        """The cache folder, or None if there is none or it must not be used."""
        folder = self._cache_dir
        if folder is None:
            return None
        if folder.is_symlink():
            if not self._warned_cache:
                self._warned_cache = True
                log.warning("the VLM cache folder %s is a symbolic link; not using it", folder)
            return None
        if create:
            try:
                folder.mkdir(exist_ok=True)
            except OSError as exc:
                log.warning("cannot create the VLM cache folder %s: %s", folder, exc)
                return None
        return folder if folder.is_dir() else None

    def _cache_get(self, key: str, request: VlmRequest) -> dict[str, Any] | None:
        folder = self._cache_folder()
        if folder is None:
            return None
        raw = read_small_file(folder / f"{key}.json")
        if raw is None:
            return None
        try:
            stored = json.loads(raw)
        except (ValueError, RecursionError):
            return None
        answer = stored.get("answer") if isinstance(stored, dict) else None
        if not isinstance(answer, dict) or validate_detailed(request.schema, answer):
            return None
        if request.check is not None and request.check(answer):
            return None
        return answer

    def _cache_put(self, key: str, answer: dict[str, Any]) -> None:
        folder = self._cache_folder(create=True)
        if folder is None:
            return
        self._write_json(folder / f"{key}.json", {"format": CACHE_FORMAT, "answer": answer})

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        """Write atomically; a failure (full disk, ...) is logged and never loses the answer."""
        tmp_name = ""
        try:
            fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
            os.fchmod(fd, umask_mode())
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False)
            os.replace(tmp_name, path)
        except OSError as exc:
            if tmp_name:
                Path(tmp_name).unlink(missing_ok=True)
            log.warning("cannot write to the VLM cache (%s); continuing without it", exc)
        except BaseException:
            if tmp_name:
                Path(tmp_name).unlink(missing_ok=True)
            raise

    # -------------------------------------------------------------------- notes
    def _notes_path(self, photo: str) -> Path | None:
        folder = self._cache_folder()
        if folder is None:
            return None
        return folder / f"notes-{hashlib.sha256(photo.encode()).hexdigest()[:24]}.json"

    def remember(self, photo: str, name: str, text: str) -> None:
        """Keep a short remark about a photo (for example its subject) for later tools."""
        notes = self._notes.setdefault(photo, {})
        notes[name] = clean_note(text)
        folder = self._cache_folder(create=True)
        path = self._notes_path(photo)
        if folder is not None and path is not None:
            self._write_json(path, {"photo": photo, "notes": notes})

    def recall(self, photo: str, name: str) -> str | None:
        notes = self._notes.get(photo)
        if notes is None:
            path = self._notes_path(photo)
            notes = {}
            if path is not None:
                raw = read_small_file(path)
                try:
                    stored = json.loads(raw) if raw is not None else None
                    loaded = stored.get("notes") if isinstance(stored, dict) else None
                    if isinstance(loaded, dict):
                        notes = {str(k): clean_note(str(v)) for k, v in loaded.items()}
                except (ValueError, RecursionError):
                    notes = {}
            self._notes[photo] = notes
        return notes.get(name)


def clean_note(text: str, limit: int = 200) -> str:
    """A note about a photo as one short line of plain text: control and format characters
    (escape sequences, newlines, bidi overrides) are dropped, the characters that are not
    English are removed and whitespace is collapsed. Notes come from a model's answer and
    are used in later prompts."""
    kept = "".join(
        c if not unicodedata.category(c).startswith("C") or c in "\t\n" else "" for c in text
    )
    return " ".join(clean_text(kept)[0].split())[:limit]


# ------------------------------------------------------------------ active session
_ACTIVE: VlmRuntime | None = None


def active_runtime() -> VlmRuntime:
    """The runtime of the current run; tools that need the model call this."""
    if _ACTIVE is None:
        raise VlmError(
            "no VLM session is active (the engine opens one for configurations that use "
            "a vlm_* tool)"
        )
    return _ACTIVE


@contextmanager
def use_runtime(runtime: VlmRuntime) -> Iterator[VlmRuntime]:
    """Make `runtime` the active one; the server is stopped when the block ends, however."""
    global _ACTIVE
    previous = _ACTIVE
    _ACTIVE = runtime
    try:
        yield runtime
    finally:
        _ACTIVE = previous
        runtime.close()


def reset() -> None:
    """Forget the active runtime without stopping anything (used by tests)."""
    global _ACTIVE
    _ACTIVE = None

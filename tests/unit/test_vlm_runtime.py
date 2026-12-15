"""The VLM runtime: requests, validation, retries, fallbacks, cache and server lifecycle."""

import base64
import json
from pathlib import Path
from typing import Any

import pytest

from nightlab import vlm
from nightlab.vlm import (
    Prompt,
    VlmReport,
    VlmRequest,
    VlmSettings,
    VlmStartError,
    VlmTimeoutError,
    VlmTransportError,
)
from tests.vlm_fakes import FakeServer, FakeTransport, make_runtime

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "minimum": 1, "maximum": 10},
        "kind": {"type": "string", "enum": ["a", "b"]},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
        "ok": {"type": "boolean"},
    },
    "required": ["score", "kind"],
    "additionalProperties": False,
}
GOOD = {"score": 7, "kind": "a"}
PROMPT = Prompt("test_prompt", 1, "You are a test.")
IMAGE = b"\xff\xd8jpeg-bytes\xff\xd9"


def request(**changes: Any) -> VlmRequest:
    values: dict[str, Any] = {
        "photo": "P1",
        "tool": "vlm_test",
        "step": "cull",
        "prompt": PROMPT,
        "user_text": "Rate it.",
        "images": [IMAGE],
        "schema": SCHEMA,
        "schema_version": 1,
        "fallback": "kept the photo",
    }
    values.update(changes)
    return VlmRequest(**values)


# --------------------------------------------------------------------- the request
def test_payload_is_deterministic_schema_constrained_and_carries_the_images() -> None:
    runtime, transport, _, _ = make_runtime([GOOD])
    assert runtime.ask(request(images=[IMAGE, b"second"])) == GOOD
    payload = transport.payloads[0]
    assert payload["temperature"] == 0
    assert isinstance(payload["seed"], int)
    assert payload["response_format"]["type"] == "json_schema"
    schema = payload["response_format"]["json_schema"]
    assert (
        schema["strict"] is True and schema["schema"] == SCHEMA and schema["name"] == "test_prompt"
    )
    system, user = payload["messages"]
    assert system == {"role": "system", "content": "You are a test."}
    parts = user["content"]
    assert [p["type"] for p in parts] == ["image_url", "image_url", "text"]
    url = parts[0]["image_url"]["url"]
    assert url == "data:image/jpeg;base64," + base64.b64encode(IMAGE).decode()
    assert parts[2]["text"] == "Rate it."
    assert payload["max_tokens"] > 0


def test_timeout_setting_is_passed_to_the_transport() -> None:
    runtime, transport, _, _ = make_runtime([GOOD], settings=VlmSettings(timeout=42))
    runtime.ask(request())
    assert transport.timeouts == [42]


def test_counts_requests_and_records_the_model() -> None:
    runtime, _, _, report = make_runtime([GOOD])
    runtime.ask(request())
    assert report.requests == 1 and report.model == "qwen3-vl-8b-q4km"


# ------------------------------------------------------- validation, retry, fallback
def test_invalid_json_is_retried_and_the_retry_is_reported() -> None:
    runtime, transport, _, report = make_runtime(["not json", GOOD])
    assert runtime.ask(request()) == GOOD
    assert len(transport.payloads) == 2
    (problem,) = report.problems
    assert (problem.photo, problem.tool, problem.step) == ("P1", "vlm_test", "cull")
    assert (problem.attempt, problem.kind, problem.fallback) == (1, "invalid_json", False)
    assert "retried" in problem.action


def test_out_of_range_value_is_retried() -> None:
    runtime, _, _, report = make_runtime([{"score": 11, "kind": "a"}, GOOD])
    assert runtime.ask(request()) == GOOD
    assert report.problems[0].kind == "out_of_range"
    assert "score" in report.problems[0].detail


@pytest.mark.parametrize(
    "answer",
    [
        {"score": 3},  # missing key
        {"score": "3", "kind": "a"},  # wrong type
        {"score": 3, "kind": "z"},  # not in the enum
        {"score": 3, "kind": "a", "extra": 1},  # additional property
        {"score": 3, "kind": "a", "tags": ["x", "y", "z"]},  # too many items
        {"score": 3.5, "kind": "a"},  # not an integer
        {"score": True, "kind": "a"},  # bool is not an integer
        [1, 2],
        "x",
    ],
)
def test_schema_violations_are_rejected(answer: Any) -> None:
    runtime, _, _, report = make_runtime([json.dumps(answer), GOOD])
    assert runtime.ask(request()) == GOOD
    assert len(report.problems) == 1 and not report.problems[0].fallback


def test_extra_check_can_reject_an_answer() -> None:
    def check(answer: dict[str, Any]) -> list[str]:
        return ["score must be even"] if answer["score"] % 2 else []

    runtime, _, _, report = make_runtime([GOOD, {"score": 8, "kind": "a"}])
    assert runtime.ask(request(check=check)) == {"score": 8, "kind": "a"}
    assert report.problems[0].kind == "out_of_range"
    assert "even" in report.problems[0].detail


def test_two_retries_then_fallback_is_recorded_for_every_attempt() -> None:
    runtime, transport, _, report = make_runtime(["x", "y", "z"])
    assert runtime.ask(request()) is None
    assert len(transport.payloads) == 3
    assert [p.attempt for p in report.problems] == [1, 2, 3]
    assert [p.fallback for p in report.problems] == [False, False, True]
    assert report.problems[0].action.startswith("retried")
    assert report.problems[2].action == "kept the photo"
    assert report.fallbacks("cull") == 1 and report.fallbacks("develop") == 0


def test_a_timeout_is_retried_and_classified() -> None:
    runtime, _, _, report = make_runtime([VlmTimeoutError("timed out after 300 s"), GOOD])
    assert runtime.ask(request()) == GOOD
    assert report.problems[0].kind == "timeout"


def test_server_errors_are_retried_and_classified() -> None:
    error = VlmTransportError("HTTP 500: boom")
    runtime, _, _, report = make_runtime([error, error, error])
    assert runtime.ask(request()) is None
    assert {p.kind for p in report.problems} == {"server_error"}
    assert "boom" in report.problems[0].detail


def test_truncated_answers_are_invalid_json() -> None:
    from tests.vlm_fakes import TruncatingTransport

    transport = TruncatingTransport()
    runtime, _, _, report = make_runtime(server=FakeServer(transport))
    assert runtime.ask(request()) is None
    assert report.problems[0].kind == "invalid_json" and "truncated" in report.problems[0].detail


class RawReplyTransport(FakeTransport):
    """Returns `reply` exactly as given to the first request, then well-formed `GOOD` replies."""

    def __init__(self, reply: dict[str, Any]) -> None:
        super().__init__([GOOD])
        self.reply = reply

    def chat(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        if not self.payloads:
            self.payloads.append(payload)
            return self.reply
        return super().chat(payload, timeout)


@pytest.mark.parametrize(
    ("reply", "detail"),
    [
        ({}, "the reply has no message content"),
        ({"choices": []}, "the reply has no message content"),
        ({"choices": [{}]}, "the reply has no message content"),
        ({"choices": [{"message": None}]}, "the reply has no message content"),
        ({"choices": [{"message": {"content": None}}]}, "the reply has no text content"),
        ({"choices": [{"message": {"content": [1]}}]}, "the reply has no text content"),
    ],
    ids=["no-choices", "empty-choices", "no-message", "null-message", "null-content", "list"],
)
def test_replies_without_text_content_are_retried(reply: dict[str, Any], detail: str) -> None:
    transport = RawReplyTransport(reply)
    runtime, _, _, report = make_runtime(server=FakeServer(transport))
    assert runtime.ask(request()) == GOOD
    assert len(transport.payloads) == 2
    (problem,) = report.problems
    assert (problem.attempt, problem.kind, problem.detail) == (1, "invalid_json", detail)


def test_answer_in_markdown_fence_is_not_accepted() -> None:
    runtime, _, _, report = make_runtime(["```json\n" + json.dumps(GOOD) + "\n```", GOOD])
    assert runtime.ask(request()) == GOOD
    assert report.problems[0].kind == "invalid_json"


def test_problem_text_is_kept_raw_in_the_report() -> None:
    runtime, _, _, report = make_runtime(["\x1b[31mred", GOOD])
    runtime.ask(request(photo="a\x1bb"))
    assert report.problems[0].photo == "a\x1bb"


# ------------------------------------------------------------------------- the cache
def test_second_identical_request_is_answered_from_the_cache(tmp_path: Path) -> None:
    runtime, transport, _server, report = make_runtime([GOOD], cache_dir=tmp_path / "vlm-cache")
    assert runtime.ask(request()) == GOOD
    assert runtime.ask(request()) == GOOD
    assert len(transport.payloads) == 1
    assert report.requests == 1 and report.cache_hits == 1
    files = list((tmp_path / "vlm-cache").iterdir())
    assert len(files) == 1 and not files[0].name.startswith(".")


def test_cache_survives_a_new_runtime(tmp_path: Path) -> None:
    cache = tmp_path / "vlm-cache"
    make_runtime([GOOD], cache_dir=cache)[0].ask(request())
    runtime, transport, server, report = make_runtime(["unused"], cache_dir=cache)
    assert runtime.ask(request()) == GOOD
    assert transport.payloads == [] and server.starts == 0 and report.cache_hits == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"images": [b"other-image"]},
        {"prompt": Prompt("test_prompt", 2, "You are a test.")},
        {"prompt": Prompt("another", 1, "You are a test.")},
        {"schema_version": 2},
        {"user_text": "Rate it again."},
    ],
    ids=["image", "prompt-version", "prompt-id", "schema-version", "user-text"],
)
def test_any_change_of_the_inputs_misses_the_cache(tmp_path: Path, changes: dict[str, Any]) -> None:
    cache = tmp_path / "vlm-cache"
    runtime, transport, _, _ = make_runtime([GOOD], cache_dir=cache)
    runtime.ask(request())
    runtime.ask(request(**changes))
    assert len(transport.payloads) == 2


def test_another_model_misses_the_cache(tmp_path: Path) -> None:
    cache = tmp_path / "vlm-cache"
    make_runtime([GOOD], cache_dir=cache)[0].ask(request())
    runtime, transport, _, _ = make_runtime(
        [GOOD], cache_dir=cache, settings=VlmSettings(model="qwen3-vl-8b-q4km-other")
    )
    runtime.ask(request())
    assert len(transport.payloads) == 1


def test_photo_and_tool_do_not_matter_for_the_cache(tmp_path: Path) -> None:
    runtime, transport, _, _ = make_runtime([GOOD], cache_dir=tmp_path / "c")
    runtime.ask(request(photo="A"))
    runtime.ask(request(photo="B", tool="other"))
    assert len(transport.payloads) == 1


def test_invalid_answers_are_not_cached(tmp_path: Path) -> None:
    cache = tmp_path / "vlm-cache"
    runtime, _, _, _ = make_runtime(["x", "y", "z"], cache_dir=cache)
    assert runtime.ask(request()) is None
    assert not cache.exists() or list(cache.iterdir()) == []


def test_corrupt_or_invalid_cache_files_are_ignored(tmp_path: Path) -> None:
    cache = tmp_path / "vlm-cache"
    runtime, transport, _, _ = make_runtime([GOOD], cache_dir=cache)
    runtime.ask(request())
    (path,) = cache.iterdir()
    for damage in ("not json", json.dumps({"answer": {"score": 99, "kind": "a"}}), "[]"):
        path.write_text(damage)
        assert runtime.ask(request()) == GOOD
    assert len(transport.payloads) == 4


def test_cache_files_have_no_temporary_leftovers(tmp_path: Path) -> None:
    cache = tmp_path / "vlm-cache"
    runtime, _, _, _ = make_runtime([GOOD], cache_dir=cache)
    runtime.ask(request())
    assert [p.name for p in cache.iterdir() if p.name.startswith(".")] == []


def test_a_symlinked_cache_folder_is_not_used(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    cache = tmp_path / "vlm-cache"
    cache.symlink_to(elsewhere)
    runtime, transport, _, _ = make_runtime([GOOD], cache_dir=cache)
    runtime.ask(request())
    runtime.ask(request())
    assert len(transport.payloads) == 2 and list(elsewhere.iterdir()) == []


def test_without_a_cache_folder_nothing_is_cached() -> None:
    runtime, transport, _, report = make_runtime([GOOD], cache_dir=None)
    runtime.ask(request())
    runtime.ask(request())
    assert len(transport.payloads) == 2 and report.cache_hits == 0


# ----------------------------------------------------------------- notes about photos
def test_notes_are_remembered_across_runtimes(tmp_path: Path) -> None:
    cache = tmp_path / "vlm-cache"
    first, _, _, _ = make_runtime(cache_dir=cache)
    first.remember("P1", "subject", "a child on a swing")
    second, _, _, _ = make_runtime(cache_dir=cache)
    assert second.recall("P1", "subject") == "a child on a swing"
    assert second.recall("P2", "subject") is None
    assert second.recall("P1", "other") is None
    assert not [p for p in cache.iterdir() if p.name.startswith(".")]


def test_notes_work_without_a_cache_folder() -> None:
    runtime, _, _, _ = make_runtime(cache_dir=None)
    runtime.remember("P1", "subject", "x")
    assert runtime.recall("P1", "subject") == "x"


# ------------------------------------------------------------------ server lifecycle
def test_the_server_starts_lazily_once_and_stops_on_close() -> None:
    runtime, _, server, _ = make_runtime([GOOD])
    assert server.starts == 0
    runtime.ask(request())
    runtime.ask(request(user_text="again"))
    assert server.starts == 1 and server.stops == 0
    runtime.close()
    runtime.close()
    assert server.stops == 1


def test_a_cache_hit_never_starts_the_server(tmp_path: Path) -> None:
    cache = tmp_path / "c"
    make_runtime([GOOD], cache_dir=cache)[0].ask(request())
    runtime, _, server, _ = make_runtime(cache_dir=cache)
    runtime.ask(request())
    runtime.close()
    assert server.starts == 0 and server.stops == 0


def test_start_failure_is_a_run_level_error_and_is_not_retried() -> None:
    transport = FakeTransport([GOOD])
    runtime, _, server, report = make_runtime(server=FakeServer(transport, fail_start="no GPU"))
    with pytest.raises(VlmStartError, match="no GPU"):
        runtime.ask(request())
    with pytest.raises(VlmStartError, match="no GPU"):
        runtime.ask(request(photo="P2"))
    assert server.starts == 1
    assert report.problems == []  # a start failure is not a per-photo fallback


def test_session_stops_the_server_on_error_and_on_interrupt() -> None:
    for exc in (RuntimeError("boom"), KeyboardInterrupt()):
        runtime, _, server, _ = make_runtime([GOOD])
        with pytest.raises(type(exc)), vlm.use_runtime(runtime):
            runtime.ask(request())
            raise exc
        assert server.stops == 1


def test_use_runtime_installs_and_removes_the_active_runtime() -> None:
    runtime, _, _, _ = make_runtime([GOOD])
    with pytest.raises(vlm.VlmError, match="no VLM session"):
        vlm.active_runtime()
    with vlm.use_runtime(runtime):
        assert vlm.active_runtime() is runtime
    with pytest.raises(vlm.VlmError):
        vlm.active_runtime()


def test_report_to_dict_is_json_serialisable() -> None:
    runtime, _, _, report = make_runtime(["x", GOOD])
    runtime.ask(request())
    runtime.close()
    data = json.loads(json.dumps(report.to_dict()))
    assert set(data) == {
        "model",
        "external_server",
        "server_started",
        "server_stopped",
        "requests",
        "cache_hits",
        "problems",
    }
    assert data["problems"][0]["kind"] == "invalid_json"
    assert data["server_started"] and data["server_stopped"]


def test_schema_helper_reports_paths() -> None:
    assert vlm.validate_schema(SCHEMA, GOOD) == []
    problems = vlm.validate_schema(SCHEMA, {"score": 99, "kind": "q"})
    assert any("score" in p for p in problems) and any("kind" in p for p in problems)


def test_report_dataclass_defaults() -> None:
    report = VlmReport()
    assert report.problems == [] and report.requests == 0 and report.fallbacks("cull") == 0

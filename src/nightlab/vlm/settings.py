"""The `[vlm]` section of the pipeline configuration."""

import ipaddress
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit


def is_nan(value: object) -> bool:
    return isinstance(value, float) and value != value


#: Catalogue name of a VLM -> catalogue name of its multimodal projector.
VLM_MODELS: Mapping[str, str] = {"qwen3-vl-8b-q4km": "qwen3-vl-8b-mmproj-f16"}

DEFAULT_MODEL = "qwen3-vl-8b-q4km"
ALLOWED_KEYS = (
    "model",
    "gpu_layers",
    "context",
    "threads",
    "timeout",
    "preview_side",
    "endpoint",
    "api_key_env",
    "ubatch",
    "start_timeout",
)


@dataclass(frozen=True)
class VlmSettings:
    model: str = DEFAULT_MODEL
    #: layers on the GPU; 0 = CPU only
    gpu_layers: int = 99
    context: int = 8192
    threads: int = 8
    #: seconds per request
    timeout: float = 300
    #: long side of the images sent to the model
    preview_side: int = 1280
    #: an already running server (loopback only); None = nightlab starts one
    endpoint: str | None = None
    #: name of an environment variable holding the API key of an external server
    api_key_env: str | None = None
    #: physical batch size of the server (`ubatch`); None = the default of llama-server
    ubatch: int | None = None
    #: seconds to wait for an external server to become ready (it may still be loading)
    start_timeout: float = 600.0

    @classmethod
    def from_table(cls, table: Mapping[str, Any]) -> "VlmSettings":
        """Settings from an already validated `[vlm]` table."""
        return cls(**{key: value for key, value in table.items() if key in ALLOWED_KEYS})


def _is_int(value: Any, low: int, high: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def loopback_problem(endpoint: Any) -> str | None:
    """Why `endpoint` is not an acceptable loopback server address, or None."""
    if not isinstance(endpoint, str) or not endpoint:
        return "endpoint must be a URL such as http://127.0.0.1:8080"
    try:
        parts = urlsplit(endpoint)
        host = parts.hostname
        parts.port  # noqa: B018 - raises ValueError for an invalid port
    except ValueError:
        return f"endpoint {endpoint!r} is not a valid URL"
    if parts.scheme not in ("http", "https") or not host:
        return f"endpoint {endpoint!r} must be an http(s) URL with a host"
    if parts.username is not None or parts.password is not None:
        return "endpoint must not contain credentials"
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        return "endpoint must be only a scheme, host and port"
    if host != "localhost":
        try:
            if not ipaddress.ip_address(host).is_loopback:
                raise ValueError
        except ValueError:
            return (
                f"endpoint {endpoint!r} is not a loopback address: photos must never leave "
                "this machine (use 127.0.0.1, ::1 or localhost)"
            )
    return None


def parse_vlm_table(table: Any) -> tuple[dict[str, Any], list[str]]:
    """Validate a `[vlm]` table; returns (the table, error messages)."""
    if not isinstance(table, dict):
        return {}, ["[vlm] must be a table"]
    errors: list[str] = []
    for key in table:
        if key not in ALLOWED_KEYS:
            errors.append(f"[vlm]: unknown key {key!r} (allowed: {', '.join(ALLOWED_KEYS)})")
    if "model" in table:
        model = table["model"]
        if not isinstance(model, str):
            errors.append("[vlm] model must be a catalogue name (text)")
        elif model not in VLM_MODELS:
            errors.append(f"[vlm]: unknown vlm model {model!r} (known: {', '.join(VLM_MODELS)})")
    for key, low, high in (
        ("gpu_layers", 0, 999),
        ("context", 512, 1_048_576),
        ("threads", 1, 256),
        ("preview_side", 256, 4096),
        ("ubatch", 1, 8192),
    ):
        if key in table and not _is_int(table[key], low, high):
            errors.append(f"[vlm] {key} must be a whole number from {low} to {high}")
    if "timeout" in table:
        value = table["timeout"]
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or is_nan(value)
            or not 0 < value <= 86_400
        ):
            errors.append("[vlm] timeout must be a number of seconds greater than 0")
    if "start_timeout" in table:
        value = table["start_timeout"]
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or is_nan(value)
            or not 0 < value <= 86_400
        ):
            errors.append("[vlm] start_timeout must be a number of seconds greater than 0")
    if "api_key_env" in table:
        name = table["api_key_env"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            errors.append("[vlm] api_key_env must be the name of an environment variable")
    if "endpoint" in table:
        problem = loopback_problem(table["endpoint"])
        if problem:
            errors.append(f"[vlm] {problem}")
        elif isinstance(table["endpoint"], str):
            table = {**table, "endpoint": table["endpoint"].rstrip("/")}
    return table, errors

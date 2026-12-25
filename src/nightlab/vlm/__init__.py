"""Local vision-language model support: server, requests, validation, cache, records."""

from nightlab.vlm import server
from nightlab.vlm.errors import VlmError, VlmStartError, VlmTimeoutError, VlmTransportError
from nightlab.vlm.prompts import Prompt, load_prompt
from nightlab.vlm.records import VlmProblem, VlmReport
from nightlab.vlm.runtime import (
    VlmRequest,
    VlmRuntime,
    active_runtime,
    default_server_factory,
    reset,
    use_runtime,
)
from nightlab.vlm.schema import validate_detailed, validate_schema
from nightlab.vlm.server import HttpTransport, LlamaServer, external_server
from nightlab.vlm.settings import VLM_MODELS, VlmSettings, loopback_problem, parse_vlm_table
from nightlab.vlm.text import latin_text

__all__ = [
    "VLM_MODELS",
    "HttpTransport",
    "LlamaServer",
    "Prompt",
    "VlmError",
    "VlmProblem",
    "VlmReport",
    "VlmRequest",
    "VlmRuntime",
    "VlmSettings",
    "VlmStartError",
    "VlmTimeoutError",
    "VlmTransportError",
    "active_runtime",
    "default_server_factory",
    "external_server",
    "latin_text",
    "load_prompt",
    "loopback_problem",
    "parse_vlm_table",
    "reset",
    "server",
    "use_runtime",
    "validate_detailed",
    "validate_schema",
]

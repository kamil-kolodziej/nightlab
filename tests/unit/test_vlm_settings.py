"""`[vlm]` configuration: defaults, validation and the loopback-only rule."""

import pytest

from nightlab.config import ConfigError, parse_config, validate
from nightlab.registry import Registry
from nightlab.vlm import VlmSettings, parse_vlm_table


def test_defaults() -> None:
    settings = VlmSettings()
    assert settings.model == "qwen3-vl-8b-q4km"
    assert (settings.gpu_layers, settings.context, settings.threads) == (99, 8192, 8)
    assert (settings.timeout, settings.preview_side, settings.endpoint) == (300, 1280, None)


def test_valid_table_is_turned_into_settings() -> None:
    table, errors = parse_vlm_table(
        {"gpu_layers": 0, "context": 4096, "threads": 4, "timeout": 60, "preview_side": 1024}
    )
    assert errors == []
    settings = VlmSettings.from_table(table)
    assert settings.gpu_layers == 0 and settings.threads == 4 and settings.timeout == 60


def test_the_ubatch_is_a_setting_of_its_own() -> None:
    table, errors = parse_vlm_table({"ubatch": 64})
    assert errors == []
    assert VlmSettings.from_table(table).ubatch == 64
    assert VlmSettings().ubatch is None


@pytest.mark.parametrize(
    "table, message",
    [
        ({"nope": 1}, "unknown key 'nope'"),
        ({"gpu_layers": -1}, "gpu_layers"),
        ({"gpu_layers": "all"}, "gpu_layers"),
        ({"context": 100}, "context"),
        ({"threads": 0}, "threads"),
        ({"timeout": 0}, "timeout"),
        ({"timeout": True}, "timeout"),
        ({"preview_side": 100}, "preview_side"),
        ({"preview_side": 5000}, "preview_side"),
        ({"model": "gpt-9"}, "unknown vlm model"),
        ({"model": 3}, "model"),
        ({"ubatch": 0}, "ubatch"),
        ({"ubatch": 100_000}, "ubatch"),
        ({"ubatch": "64"}, "ubatch"),
    ],
)
def test_invalid_values_are_reported(table: dict[str, object], message: str) -> None:
    _, errors = parse_vlm_table(table)
    assert any(message in error for error in errors), errors


@pytest.mark.parametrize(
    "endpoint",
    ["http://127.0.0.1:8080", "http://localhost:9000", "http://[::1]:8080/", "http://127.1.2.3:1"],
)
def test_loopback_endpoints_are_accepted(endpoint: str) -> None:
    table, errors = parse_vlm_table({"endpoint": endpoint})
    assert errors == []
    assert VlmSettings.from_table(table).endpoint == endpoint.rstrip("/")


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://10.0.0.5:8080",
        "http://example.org:8080",
        "https://127.0.0.1.example.org",
        "http://0.0.0.0:8080",
        "http://192.168.1.2",
        "http://user:pw@127.0.0.1:8080",
        "ftp://127.0.0.1:8080",
        "127.0.0.1:8080",
        "http://127.0.0.1:8080/../x",
        "",
        5,
    ],
)
def test_non_loopback_endpoints_are_config_errors(endpoint: object) -> None:
    _, errors = parse_vlm_table({"endpoint": endpoint})
    assert any("endpoint" in error for error in errors), errors


def test_pipeline_config_collects_vlm_errors() -> None:
    config = parse_config({"steps": {"import": "copy"}, "vlm": {"endpoint": "http://10.1.1.1"}})
    assert any("[vlm]" in error and "loopback" in error for error in config.parse_errors)
    with pytest.raises(ConfigError, match="loopback"):
        validate(config, Registry())


def test_pipeline_config_keeps_valid_table() -> None:
    config = parse_config({"steps": {"import": "copy"}, "vlm": {"threads": 3}})
    assert config.parse_errors == []
    assert config.vlm_settings().threads == 3
    assert parse_config({"steps": {"import": "copy"}}).vlm_settings() == VlmSettings()


def test_vlm_table_must_be_a_table() -> None:
    config = parse_config({"steps": {"import": "copy"}, "vlm": 3})
    assert any("[vlm] must be a table" in error for error in config.parse_errors)

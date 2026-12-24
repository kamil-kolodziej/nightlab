from pathlib import Path

import pytest

from nightlab.config import (
    ConfigError,
    PipelineConfig,
    default_config_path,
    load_config,
    parse_config,
    resolve_config_path,
    validate,
)
from tests.fakes import stub_registry


def cfg(steps: dict[str, object], options: dict[str, object] | None = None) -> PipelineConfig:
    return parse_config({"steps": steps, "options": options or {}})


def errors_of(config: PipelineConfig) -> str:
    with pytest.raises(ConfigError) as exc:
        validate(config, stub_registry())
    return "\n".join(exc.value.problems)


def test_default_config_file_parses() -> None:
    config = load_config(default_config_path())
    assert config.steps["import"].tools == ("link",)
    assert config.steps["develop"].tools == ("basic",)
    assert config.steps["cull"].tools == ("blur", "series")
    assert config.options["jpeg"]["quality"] == 92


def test_default_config_validates_with_stub_registry() -> None:
    assert validate(load_config(default_config_path()), stub_registry()) == []


def test_missing_steps_default_to_none() -> None:
    config = cfg({"import": "link", "deliver": "copy"})
    assert config.steps["cull"].kind == "none"
    assert config.steps["export"].kind == "none"
    validate(config, stub_registry())


def test_missing_import_is_error() -> None:
    assert "import" in errors_of(cfg({"deliver": "copy"}))


def test_unknown_step_key() -> None:
    msg = errors_of(cfg({"import": "link", "deliver": "copy", "bogus": "none"}))
    assert "bogus" in msg


def test_unknown_tool_lists_available() -> None:
    msg = errors_of(cfg({"import": "link", "deliver": "copy", "develop": "nope"}))
    assert "nope" in msg
    assert "basic" in msg


def test_import_none_is_error() -> None:
    assert "import" in errors_of(cfg({"import": "none", "deliver": "copy"}))


def test_manual_in_list_and_none_in_list() -> None:
    msg = errors_of(
        cfg({"import": "link", "deliver": "copy", "local": ["clahe", "manual"], "style": ["none"]})
    )
    assert "manual" in msg
    assert "none" in msg


def test_tool_in_wrong_step() -> None:
    msg = errors_of(cfg({"import": "link", "deliver": "copy", "cull": "basic"}))
    assert "basic" in msg
    assert "cull" in msg


def test_list_of_tools_accepted() -> None:
    config = cfg({"import": "link", "deliver": "copy", "local": ["clahe", "clahe"]})
    assert config.steps["local"].kind == "tools"
    assert config.steps["local"].tools == ("clahe", "clahe")
    validate(config, stub_registry())


def test_wrong_type() -> None:
    msg = errors_of(cfg({"import": "link", "deliver": "copy", "style": 5}))
    assert "style" in msg


def test_import_manual_accepted() -> None:
    validate(cfg({"import": "manual", "deliver": "copy"}), stub_registry())


def test_options_for_unused_tool_is_warning() -> None:
    config = cfg({"import": "link", "deliver": "copy"}, {"clahe": {"amount": 0.2}})
    warnings = validate(config, stub_registry())
    assert any("clahe" in w for w in warnings)


def test_unknown_option_key_is_error() -> None:
    config = cfg(
        {"import": "link", "deliver": "copy", "local": "clahe"}, {"clahe": {"strength": 1}}
    )
    assert "strength" in errors_of(config)


def test_options_table_must_be_table() -> None:
    config = cfg({"import": "link", "deliver": "copy", "local": "clahe"}, {"clahe": 3})
    assert "clahe" in errors_of(config)


def test_kind_chain_develop_none_export_jpeg_is_error() -> None:
    msg = errors_of(cfg({"import": "link", "deliver": "copy", "develop": "none", "export": "jpeg"}))
    assert "export" in msg
    assert "raw" in msg


def test_kind_chain_ok_cases() -> None:
    validate(
        cfg({"import": "link", "deliver": "copy", "develop": "basic", "export": "jpeg"}),
        stub_registry(),
    )
    validate(cfg({"import": "link", "deliver": "copy"}), stub_registry())


def test_kind_chain_passthrough_in_middle_is_ok() -> None:
    # clahe does not accept raw: passes through silently (only export/deliver are strict)
    validate(
        cfg({"import": "link", "deliver": "copy", "local": "clahe", "develop": "none"}),
        stub_registry(),
    )


def test_kind_chain_manual_makes_kind_unknown() -> None:
    # after a manual gate the kind is unknown, so the strict export check is skipped
    validate(
        cfg({"import": "link", "deliver": "copy", "develop": "manual", "export": "jpeg"}),
        stub_registry(),
    )


def test_a_manual_cull_does_not_hide_a_kind_mismatch() -> None:
    # a manual cull only selects photos, so the simulated kind goes through it
    msg = errors_of(
        cfg(
            {
                "import": "link",
                "deliver": "copy",
                "cull": "manual",
                "develop": "none",
                "export": "jpeg",
            }
        )
    )
    assert "export" in msg
    assert "raw" in msg


def test_a_manual_cull_with_a_compatible_chain_is_accepted() -> None:
    validate(
        cfg(
            {
                "import": "link",
                "deliver": "copy",
                "cull": "manual",
                "develop": "basic",
                "export": "jpeg",
            }
        ),
        stub_registry(),
    )


def test_kind_chain_known_again_after_producing_tool() -> None:
    # develop=manual (unknown) -> clahe keeps it unknown; plain none steps stay strict
    validate(
        cfg({"import": "link", "deliver": "copy", "develop": "manual", "local": "clahe"}),
        stub_registry(),
    )
    msg = errors_of(
        cfg({"import": "link", "deliver": "copy", "export": "jpeg"}),
    )
    assert "export" in msg


@pytest.mark.parametrize("value", [["link"], ["link", "copy"]])
def test_import_must_not_be_a_list(value: list[str]) -> None:
    assert "import" in errors_of(cfg({"import": value, "deliver": "copy"}))


def test_deliver_none_is_error() -> None:
    assert "deliver" in errors_of(cfg({"import": "link", "deliver": "none"}))


def test_all_errors_collected() -> None:
    msg = errors_of(
        cfg({"import": "none", "deliver": "copy", "develop": "nope", "bogus": "x", "style": 1})
    )
    for needle in ("import", "nope", "bogus", "style"):
        assert needle in msg


def test_resolution_order(tmp_path: Path) -> None:
    explicit = tmp_path / "a.toml"
    snapshot = tmp_path / "pipeline.toml"
    explicit.write_text("")
    snapshot.write_text("")
    assert resolve_config_path(explicit, snapshot) == explicit
    assert resolve_config_path(None, snapshot) == snapshot
    missing = tmp_path / "missing.toml"  # a job whose snapshot is gone is an error, not the default
    with pytest.raises(ConfigError) as excinfo:
        resolve_config_path(None, missing)
    assert str(missing) in str(excinfo.value)
    assert resolve_config_path(explicit, missing) == explicit
    assert resolve_config_path(None, None) == default_config_path()


def test_load_config_errors(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("[steps\n")
    with pytest.raises(ConfigError):
        load_config(bad)
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.toml")


def test_models_table_parsing() -> None:
    from nightlab.config import parse_config

    assert parse_config({"steps": {"import": "link"}}).offline is False
    assert parse_config({"steps": {"import": "link"}, "models": {"offline": True}}).offline is True
    bad = parse_config({"steps": {"import": "link"}, "models": {"offline": "yes", "x": 1}})
    assert any("offline must be" in e for e in bad.parse_errors)
    assert any("unknown key 'x'" in e for e in bad.parse_errors)
    assert any("[models] must be a table" in e for e in parse_config({"models": 3}).parse_errors)


def test_judges_in_lists_and_kind_chain() -> None:
    from nightlab.config import parse_config
    from nightlab.registry import Registry
    from tests.fakes import RejectOdd, StubBasic, StubDeliver, StubJpeg, StubLink

    registry = Registry([StubLink, StubBasic, StubJpeg, StubDeliver, RejectOdd])
    config = parse_config(
        {
            "steps": {
                "import": "link",
                "cull": ["reject_odd"],
                "develop": "basic",
                "export": ["reject_odd", "jpeg"],
                "deliver": "copy",
            }
        }
    )
    assert validate(config, registry) == []


def test_judge_in_deliver_is_a_config_error() -> None:
    from nightlab.config import parse_config
    from nightlab.registry import Registry
    from tests.fakes import _Judge

    class DeliverJudge(_Judge):
        name = "late_judge"
        steps = frozenset({"deliver"})

    registry = Registry([DeliverJudge])
    config = parse_config({"steps": {"import": "manual", "deliver": "late_judge"}})
    with pytest.raises(ConfigError, match="cannot be used in step 'deliver'"):
        validate(config, registry)

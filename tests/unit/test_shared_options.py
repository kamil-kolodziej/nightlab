"""One `[options.<name>]` table shared by several tools of the same name."""

from typing import Any

import pytest

from nightlab.config import ConfigError, parse_config, validate
from tests.fakes import make_registry


def check(options: dict[str, Any]) -> list[str]:
    data = {
        "steps": {"import": "copy", "deliver": "copy"},
        "options": {"copy": options},
    }
    return validate(parse_config(data), make_registry())


def test_key_accepted_by_one_of_the_tools_is_valid() -> None:
    assert check({"rename": "date"}) == []


def test_key_accepted_by_no_tool_is_rejected() -> None:
    with pytest.raises(ConfigError, match="renmae"):
        check({"renmae": "date"})


def test_bad_value_of_an_accepted_key_is_still_rejected() -> None:
    with pytest.raises(ConfigError, match="rename must be one of"):
        check({"rename": "time"})


def test_mixed_valid_and_unknown_keys() -> None:
    with pytest.raises(ConfigError) as info:
        check({"rename": "date", "typo": 1})
    assert "unknown option 'typo'" in str(info.value)
    assert "unknown option 'rename'" not in str(info.value)

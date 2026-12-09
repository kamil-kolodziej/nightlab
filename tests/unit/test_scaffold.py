import subprocess
import sys

import nightlab


def test_version() -> None:
    assert isinstance(nightlab.__version__, str)
    assert nightlab.__version__


def test_module_entry() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "nightlab", "--help"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0
    assert "nightlab" in result.stdout


def test_version_matches_package_metadata() -> None:
    from importlib.metadata import version

    assert nightlab.__version__ == "0.4.1"
    assert version("nightlab") == nightlab.__version__


def test_check_number_helper() -> None:
    from nightlab.tools.base import check_number

    assert check_number({"x": 0.5}, "x", 0, 1) == []
    assert check_number({}, "x", 0, 1) == []
    for bad in (True, "a", float("nan"), -1, 2):
        assert "x must be a number from 0 to 1" in check_number({"x": bad}, "x", 0, 1)[0]
    assert "above 0" in check_number({"x": 0}, "x", 0, 1, low_open=True)[0]
    assert "whole number" in check_number({"x": 1.5}, "x", 0, 3, integer=True)[0]
    assert check_number({"x": 2}, "x", 0, 3, integer=True) == []

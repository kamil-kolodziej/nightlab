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

    assert nightlab.__version__ == "0.3.0"
    assert version("nightlab") == nightlab.__version__

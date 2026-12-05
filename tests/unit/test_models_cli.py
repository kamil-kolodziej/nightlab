"""`nightlab models` and the model handling of `nightlab run` (downloads are faked)."""

from pathlib import Path

import pytest

from nightlab import models
from nightlab.cli import main
from nightlab.models import ModelSpec, model_path
from nightlab.registry import Registry
from tests.conftest import make_source_jpeg
from tests.fakes import _Base, make_registry
from tests.helpers import write_config
from tests.unit.test_models import PAYLOAD, FakeFetch, make_spec


class UsesModel(_Base):
    name = "uses_model"
    steps = frozenset({"local"})
    accepts = frozenset({"tiff", "jpeg"})
    requires_models = ("demo",)

    def run(self, input_path, out_dir, ctx):  # type: ignore[no-untyped-def]
        out = self._out(input_path, out_dir)
        out.write_bytes(input_path.read_bytes())
        return out


def spec(name: str) -> ModelSpec:
    return {s.name: s for s in (make_spec(), make_spec(b"other-payload", name="other"))}[name]


class RoutedFetch(FakeFetch):
    """Serves the payload that matches the requested model unless `data` is overridden."""

    payloads: dict[str, bytes] = {}  # noqa: RUF012
    override: bytes | None = None

    def __call__(self, url: str, timeout: float):  # type: ignore[no-untyped-def]
        self.data = self.override if self.override is not None else self.payloads[url]
        return super().__call__(url, timeout)


@pytest.fixture
def fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RoutedFetch:
    monkeypatch.setenv("NIGHTLAB_MODELS_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("NIGHTLAB_OFFLINE", raising=False)
    other = make_spec(b"other-payload", name="other")
    monkeypatch.setattr(models, "BUILTIN_MODELS", (make_spec(), other))
    fake = RoutedFetch()
    fake.payloads = {spec("demo").url: PAYLOAD, spec("other").url: b"other-payload"}
    monkeypatch.setattr(models, "default_fetch", fake)
    monkeypatch.setattr(
        Registry, "from_entry_points", classmethod(lambda cls: make_registry(UsesModel))
    )
    return fake


def test_models_list_shows_cache_state(
    fetch: RoutedFetch, capsys: pytest.CaptureFixture[str]
) -> None:
    models.ensure_model(spec("demo"), fetch=fetch)
    assert main(["models", "list"]) == 0
    rows = {line.split()[0]: line for line in capsys.readouterr().out.splitlines()}
    assert "name" in rows["name"] and "license" in rows["name"] and "cached" in rows["name"]
    assert rows["demo"].split()[-1] == "yes" and "MIT" in rows["demo"]
    assert rows["other"].split()[-1] == "no"


def test_models_download_named(fetch: RoutedFetch, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["models", "download", "demo"]) == 0
    assert model_path(spec("demo")).read_bytes() == PAYLOAD
    assert len(fetch.calls) == 1
    assert "demo" in capsys.readouterr().out
    assert main(["models", "download", "demo"]) == 0
    assert len(fetch.calls) == 1  # cached the second time
    assert "already" in capsys.readouterr().out


def test_models_download_unknown_name(
    fetch: RoutedFetch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["models", "download", "nope"]) == 1
    err = capsys.readouterr().err
    assert "nope" in err and "demo" in err
    assert fetch.calls == []


def test_models_download_all(fetch: RoutedFetch) -> None:
    assert main(["models", "download", "--all"]) == 0
    assert models.is_cached(spec("demo")) and models.is_cached(spec("other"))


def test_models_download_default_is_what_the_config_needs(
    fetch: RoutedFetch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = write_config(tmp_path / "c.toml", local="uses_model")
    assert main(["models", "download", "--config", str(cfg)]) == 0
    assert [c[0] for c in fetch.calls] == [spec("demo").url]
    assert models.is_cached(spec("demo")) and not models.is_cached(spec("other"))


def test_models_download_default_config_needs_nothing(
    fetch: RoutedFetch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = write_config(tmp_path / "c.toml")
    assert main(["models", "download", "--config", str(cfg)]) == 0
    assert fetch.calls == []
    assert "nothing to download" in capsys.readouterr().out


def test_models_download_offline_is_an_error(
    fetch: RoutedFetch, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("NIGHTLAB_OFFLINE", "1")
    assert main(["models", "download", "demo"]) == 1
    assert "offline" in capsys.readouterr().err
    assert fetch.calls == []


def test_models_download_offline_with_everything_cached_is_fine(
    fetch: RoutedFetch, monkeypatch: pytest.MonkeyPatch
) -> None:
    models.ensure_model(spec("demo"), fetch=fetch)
    monkeypatch.setenv("NIGHTLAB_OFFLINE", "1")
    assert main(["models", "download", "demo"]) == 0


def test_models_download_failure_exits_1(
    fetch: RoutedFetch, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch.override = b"tampered" * 10
    assert main(["models", "download", "demo"]) == 1
    assert "checksum" in capsys.readouterr().err
    assert not model_path(spec("demo")).exists()


def run_args(tmp_path: Path, *extra: str) -> list[str]:
    inp = tmp_path / "in"
    inp.mkdir(exist_ok=True)
    make_source_jpeg(inp / "A.JPG", orientation=1)
    cfg = write_config(tmp_path / "c.toml", local="uses_model")
    return [
        "run",
        "--input",
        str(inp),
        "--output",
        str(tmp_path / "out"),
        "--config",
        str(cfg),
        *extra,
    ]


def test_run_downloads_required_models_before_processing(
    fetch: RoutedFetch, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_existed: list[bool] = []
    original = fetch.__call__

    def spying(url: str, timeout: float):  # type: ignore[no-untyped-def]
        job_existed.append((tmp_path / "out" / ".nightlab").exists())
        return original(url, timeout)

    monkeypatch.setattr(models, "default_fetch", spying)
    assert main(run_args(tmp_path)) == 0
    assert job_existed == [False]
    assert models.is_cached(spec("demo"))
    assert (tmp_path / "out" / "A.JPG").is_file()


def test_run_does_not_download_when_cached(fetch: RoutedFetch, tmp_path: Path) -> None:
    models.ensure_model(spec("demo"), fetch=fetch)
    fetch.calls.clear()
    assert main(run_args(tmp_path)) == 0
    assert fetch.calls == []


def test_dry_run_reports_downloads_and_fetches_nothing(
    fetch: RoutedFetch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(run_args(tmp_path, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "would download" in out and "demo" in out
    assert fetch.calls == []
    assert not (tmp_path / "out").exists()
    assert not model_path(spec("demo")).exists()


def test_run_offline_with_missing_model_is_a_config_error(
    fetch: RoutedFetch,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("NIGHTLAB_OFFLINE", "1")
    assert main(run_args(tmp_path)) == 1
    assert "nightlab models download demo" in capsys.readouterr().err
    assert fetch.calls == [] and not (tmp_path / "out").exists()


def test_run_failed_download_creates_nothing(
    fetch: RoutedFetch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch.override = b"tampered" * 10
    assert main(run_args(tmp_path)) == 1
    assert "checksum" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_run_missing_package_is_a_config_error(
    fetch: RoutedFetch,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(UsesModel, "requires_packages", ("onnxruntime",), raising=False)
    monkeypatch.setattr("nightlab.requirements._find_spec", lambda name: None)
    assert main(run_args(tmp_path)) == 1
    assert "uv sync --extra ai" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_models_download_honours_offline_from_the_config(
    fetch: RoutedFetch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = write_config(tmp_path / "c.toml", "[models]\noffline = true\n", local="uses_model")
    for argv in (
        ["models", "download", "--config", str(cfg)],
        ["models", "download", "demo", "--config", str(cfg)],
        ["models", "download", "--all", "--config", str(cfg)],
    ):
        assert main(argv) == 1
        assert "offline" in capsys.readouterr().err
    assert fetch.calls == []


def test_models_download_offline_config_still_allows_cached_models(
    fetch: RoutedFetch, tmp_path: Path
) -> None:
    models.ensure_model(spec("demo"), fetch=fetch)
    cfg = write_config(tmp_path / "c.toml", "[models]\noffline = true\n", local="uses_model")
    assert main(["models", "download", "--config", str(cfg)]) == 0

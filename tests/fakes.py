"""Fake tools and helpers shared by tests."""

from pathlib import Path
from typing import Any

from nightlab.registry import Registry
from nightlab.tools.base import ToolContext, check_unknown_options

ALL_KINDS = frozenset({"raw", "tiff", "jpeg"})
EDIT_STEPS = frozenset({"local", "style", "retouch", "crop"})


class _Base:
    name = "base"
    steps: frozenset[str] = frozenset()
    accepts: frozenset[str] = ALL_KINDS
    produces: str | None = None
    allowed_options: frozenset[str] = frozenset()

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return check_unknown_options(options, self.allowed_options)

    def _out(self, input_path: Path, out_dir: Path, suffix: str | None = None) -> Path:
        return out_dir / f"{input_path.stem}{suffix or input_path.suffix}"


class FakeDevelop(_Base):
    name = "fake_develop"
    steps = frozenset({"develop"})
    accepts = frozenset({"raw"})
    produces = "tiff"

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        out = self._out(input_path, out_dir, ".tif")
        out.write_bytes(b"TIFF:" + input_path.read_bytes())
        return out


class _Appender(_Base):
    steps = EDIT_STEPS | {"export", "cull"}
    accepts = frozenset({"tiff", "jpeg"})
    tag = b"+?"

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        out = self._out(input_path, out_dir)
        out.write_bytes(input_path.read_bytes() + self.tag)
        return out


class FakeA(_Appender):
    name = "fake_a"
    tag = b"+A"


class FakeB(_Appender):
    name = "fake_b"
    tag = b"+B"


class FakeUpper(_Appender):
    name = "fake_upper"
    tag = b"+U"


class FakeExport(_Base):
    name = "fake_export"
    steps = frozenset({"export"})
    accepts = frozenset({"tiff", "jpeg"})
    produces = "jpeg"

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        out = self._out(input_path, out_dir, ".jpg")
        out.write_bytes(b"JPEG:" + input_path.read_bytes())
        return out


class Boom(_Base):
    """Fails (after writing a partial file) for the photo given in option `fail_id`."""

    name = "boom"
    steps = EDIT_STEPS | {"develop", "export"}
    allowed_options = frozenset({"fail_id"})

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        out = self._out(input_path, out_dir)
        out.write_bytes(b"partial")
        if ctx.options.get("fail_id") == ctx.photo_id:
            raise RuntimeError(f"boom on {ctx.photo_id}")
        out.write_bytes(input_path.read_bytes())
        return out


class Recorder(_Base):
    """Records the contexts it is called with."""

    name = "recorder"
    steps = EDIT_STEPS | {"develop", "export"}
    calls: list[ToolContext] = []  # noqa: RUF012

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        Recorder.calls.append(ctx)
        out = self._out(input_path, out_dir)
        out.write_bytes(input_path.read_bytes())
        return out


class Saboteur(_Base):
    """Creates `<drop_into>/<stem>.jpg` while running, simulating a race in the output."""

    name = "saboteur"
    steps = frozenset({"deliver"})
    allowed_options = frozenset({"drop_into"})

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        (Path(ctx.options["drop_into"]) / f"{ctx.photo_id}.jpg").write_bytes(b"racer")
        out = self._out(input_path, out_dir, ".jpg")
        out.write_bytes(input_path.read_bytes())
        return out


class Escaper(_Base):
    """Violates the contract: returns its input instead of a file inside out_dir."""

    name = "escaper"
    steps = EDIT_STEPS | {"develop", "export"}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        return input_path


class Interrupter(_Base):
    name = "interrupter"
    steps = EDIT_STEPS | {"develop", "export"}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        (out_dir / "partial.tmp").write_bytes(b"x")
        raise KeyboardInterrupt


class Terminator(_Base):
    name = "terminator"
    steps = EDIT_STEPS | {"develop", "export"}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        import os
        import signal

        os.kill(os.getpid(), signal.SIGTERM)
        return input_path


FAKE_TOOLS = [
    Escaper,
    Interrupter,
    Terminator,
    FakeDevelop,
    FakeA,
    FakeB,
    FakeUpper,
    FakeExport,
    Boom,
    Recorder,
    Saboteur,
]


def make_registry(*extra: Any, builtins: bool = True) -> Registry:
    """Registry with fakes plus (optionally) the built-in import/deliver tools."""
    registry = Registry(FAKE_TOOLS)
    if builtins:
        from nightlab.tools.deliver import CopyDeliver
        from nightlab.tools.importers import CopyImport, LinkImport

        for tool in (LinkImport, CopyImport, CopyDeliver):
            registry.add(tool)
    for tool in extra:
        registry.add(tool)
    return registry


class StubBasic(_Base):
    name = "basic"
    steps = frozenset({"develop"})
    accepts = frozenset({"raw"})
    produces = "tiff"
    allowed_options = frozenset({"target_key"})


class StubClahe(_Base):
    name = "clahe"
    steps = frozenset({"local", "style"})
    accepts = frozenset({"tiff", "jpeg"})
    allowed_options = frozenset({"amount"})


class StubJpeg(_Base):
    name = "jpeg"
    steps = frozenset({"export"})
    accepts = frozenset({"tiff", "jpeg"})
    produces = "jpeg"
    allowed_options = frozenset({"quality", "sharpen"})


class StubDeliver(_Base):
    name = "copy"
    steps = frozenset({"deliver"})


class StubLink:
    name = "link"
    steps = frozenset({"import"})
    needs_input = True

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return check_unknown_options(options, frozenset())

    def run_import(self, *args: Any) -> list[Path]:
        return []


class StubCopy(StubLink):
    name = "copy"


def stub_registry() -> Registry:
    """Registry mimicking the metadata of the built-in tools."""
    return Registry([StubLink, StubCopy, StubBasic, StubClahe, StubJpeg, StubDeliver])

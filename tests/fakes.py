"""Fake tools and helpers shared by tests."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nightlab.registry import Registry
from nightlab.tools.base import JudgeInput, ToolContext, Verdict, check_unknown_options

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


class Killer(_Base):
    """A hard stop: the process dies by SIGKILL, so nothing can clean up or write."""

    name = "killer"
    steps = EDIT_STEPS | {"develop", "export"}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        import os
        import signal

        os.kill(os.getpid(), signal.SIGKILL)
        return input_path


JUDGE_STEPS = frozenset({"cull", "develop", "local", "style", "retouch", "crop", "export"})


class _Judge:
    name = "judge"
    steps = JUDGE_STEPS
    accepts: frozenset[str] = ALL_KINDS
    group = False
    allowed_options: frozenset[str] = frozenset()

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return check_unknown_options(options, self.allowed_options)

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        raise NotImplementedError

    def judge_group(self, photos: Sequence[JudgeInput], ctx: ToolContext) -> Mapping[str, Verdict]:
        raise NotImplementedError


class RejectOdd(_Judge):
    """Rejects photos whose stem ends with an odd digit; records what it saw."""

    name = "reject_odd"
    seen: list[JudgeInput] = []  # noqa: RUF012

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        RejectOdd.seen.append(photo)
        odd = int(photo.stem[-1]) % 2 == 1
        return Verdict(
            keep=not odd,
            reason="odd number" if odd else "",
            scores={"odd": float(odd)},
            hints=("looks odd",) if odd else (),
        )


class GroupKeepFirst(_Judge):
    """Group judge: keeps the first stem of the batch, rejects the rest."""

    name = "keep_first"
    group = True
    batches: list[list[str]] = []  # noqa: RUF012

    def judge_group(self, photos: Sequence[JudgeInput], ctx: ToolContext) -> Mapping[str, Verdict]:
        stems = sorted(p.stem for p in photos)
        GroupKeepFirst.batches.append(stems)
        return {
            stem: Verdict(
                keep=stem == stems[0],
                reason=f"alternative to {stems[0]}",
                scores={"rank": float(i)},
            )
            for i, stem in enumerate(stems)
        }


class BoomJudge(_Judge):
    """Raises for the photo given in option `fail_id`."""

    name = "boom_judge"
    allowed_options = frozenset({"fail_id"})

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        if ctx.options.get("fail_id") == photo.stem:
            raise RuntimeError(f"judge boom on {photo.stem}")
        return Verdict(keep=True)


class BoomGroup(_Judge):
    name = "boom_group"
    group = True

    def judge_group(self, photos: Sequence[JudgeInput], ctx: ToolContext) -> Mapping[str, Verdict]:
        raise RuntimeError("group boom")


class BadJudge(_Judge):
    """Violates the contract: returns something that is not a Verdict."""

    name = "bad_judge"

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        return "keep"  # type: ignore[return-value]


class ForgetfulGroup(_Judge):
    """Group judge that forgets the last photo of the batch."""

    name = "forgetful_group"
    group = True

    def judge_group(self, photos: Sequence[JudgeInput], ctx: ToolContext) -> Mapping[str, Verdict]:
        return {p.stem: Verdict(keep=True) for p in sorted(photos, key=lambda p: p.stem)[:-1]}


class NotAMappingGroup(_Judge):
    """Group judge that returns something that is not a mapping."""

    name = "not_a_mapping_group"
    group = True

    def judge_group(self, photos: Sequence[JudgeInput], ctx: ToolContext) -> Mapping[str, Verdict]:
        return None  # type: ignore[return-value]


class InPlaceWriter(_Base):
    """Violates the contract: appends to its input file before writing its output."""

    name = "in_place_writer"
    steps = EDIT_STEPS | {"develop", "export"}

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        with input_path.open("ab") as handle:
            handle.write(b"tampered")
        out = self._out(input_path, out_dir)
        out.write_bytes(b"output")
        return out


class SourceTamperingJudge(_Judge):
    """Violates the contract: writes to the photo's source files while judging."""

    name = "source_tamperer"

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        for source in ctx.source_files:
            with source.open("ab") as handle:
                handle.write(b"tampered")
        return Verdict(keep=True)


class RawOnlyJudge(_Judge):
    """Accepts only raw files and rejects them all; others must pass through."""

    name = "raw_only_reject"
    accepts = frozenset({"raw"})

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        return Verdict(keep=False, reason="raw rejected")


class ScoreSpy(_Judge):
    """Keeps everything and records the scores and working file it is shown."""

    name = "score_spy"
    seen: list[tuple[str, dict[str, float], bytes]] = []  # noqa: RUF012

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        ScoreSpy.seen.append((photo.stem, dict(photo.scores), photo.working_file.read_bytes()))
        return Verdict(keep=True)


class Scorer(_Base):
    """Processing tool that reports a score and a hint."""

    name = "scorer"
    steps = EDIT_STEPS | {"develop", "export", "cull"}
    accepts = frozenset({"tiff", "jpeg", "raw"})

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        ctx.add_score("quality", 0.5)
        ctx.add_hint(f"scorer hint for {ctx.photo_id}")
        out = self._out(input_path, out_dir)
        out.write_bytes(input_path.read_bytes() + b"+S")
        return out


class Noted(_Base):
    """Develop tool that reports a score, a hint and applied data, or nothing (`quiet`)."""

    name = "noted"
    steps = frozenset({"develop", "deliver"})
    round = 1  # what the tool "measured" in this run
    quiet = False  # report nothing at all

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        if not self.quiet:
            ctx.add_score("quality", float(Noted.round))
            ctx.add_hint(f"noted hint of run {Noted.round} for {ctx.photo_id}")
            ctx.add_applied({"round": Noted.round})
        out = self._out(input_path, out_dir)
        out.write_bytes(input_path.read_bytes() + b"+N")
        return out


FAKE_TOOLS = [
    RejectOdd,
    GroupKeepFirst,
    BoomJudge,
    BoomGroup,
    BadJudge,
    ForgetfulGroup,
    NotAMappingGroup,
    RawOnlyJudge,
    InPlaceWriter,
    SourceTamperingJudge,
    ScoreSpy,
    Scorer,
    Noted,
    Escaper,
    Interrupter,
    Terminator,
    Killer,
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
    allowed_options = frozenset({"target_key", "denoise"})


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
    from nightlab.tools.judge_blur import BlurJudge
    from nightlab.tools.judge_series import SeriesJudge

    return Registry(
        [StubLink, StubCopy, StubBasic, StubClahe, StubJpeg, StubDeliver, BlurJudge, SeriesJudge]
    )


def reset_fake_state() -> None:
    """Forget what the recording fakes saw (called by an autouse fixture)."""
    RejectOdd.seen.clear()
    GroupKeepFirst.batches.clear()
    ScoreSpy.seen.clear()
    Recorder.calls.clear()

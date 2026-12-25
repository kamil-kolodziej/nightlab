# Writing a nightlab plugin

Tools are classes registered under the entry point group `nightlab.tools`:

```toml
# pyproject.toml of your plugin
[project.entry-points."nightlab.tools"]
"retouch.mytool" = "my_package.tools:MyTool"
```

```python
from pathlib import Path
from nightlab.plugin import (
    ToolContext,
)  # the plugin API (also: Tool, ImportTool, PhotoError)


class MyTool:
    name = "mytool"  # the name used in the config
    steps = frozenset({"retouch"})  # steps where it may be used
    accepts = frozenset({"tiff", "jpeg"})  # input kinds: raw, tiff, jpeg
    produces = None  # output kind, None = same as input

    def validate_options(self, options: dict) -> list[str]:
        return []  # error messages for bad [options.mytool]

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        out = out_dir / f"{input_path.stem}{input_path.suffix}"
        ...  # write a NEW file, never modify input_path
        return out
```

`ToolContext` provides `photo_id`, `options`, `input_kind`, `source_files` (the RAW and
camera JPEG of the photo, for metadata), `logger`, and two methods to report back:
`ctx.add_score(name, value)` and `ctx.add_hint(text)`. (Group judges report scores and hints
through their `Verdict`s only; the context of a group call belongs to no photo.) Import tools define `name`,
`steps = {"import"}`, `needs_input` and `run_import(input_dir, import_dir, ctx)`.
An import tool may also set `imports_selected = True` and accept
`run_import(..., only=names)`, which imports only the input files with those names and never
overwrites an existing entry. nightlab passes `only` when it creates the job too, so the job
records exactly the files it imported. A file that arrives in the input folder while the job is
being created is imported by the next run, unless its photo is already in the job (then it is
skipped with a warning), so start nightlab only after copying into the input folder has
finished. Only such a tool
imports the photos added to the input folder of an existing job; the built-in `link` and `copy`
do.
The same tool name may exist for different steps; tools are resolved by (step, name).

A **judge** evaluates photos and never writes images. A `SingleJudge` sets `group = False`
and implements `judge(photo, ctx) -> Verdict`; a `GroupJudge` sets `group = True` and
implements `judge_group(photos, ctx) -> {stem: Verdict}`, which receives all candidates of a
step at once (`Judge` is the union of both). A judge whose `group` flag does not match its
method is not registered, with a warning:

```python
from nightlab.plugin import JudgeInput, ToolContext, Verdict, load_preview


class TooDark:
    name = "toodark"
    steps = frozenset({"cull"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = False

    def validate_options(self, options: dict) -> list[str]:
        return []

    def judge(self, photo: JudgeInput, ctx: ToolContext) -> Verdict:
        brightness = float(load_preview(photo).mean())  # BGR uint8, upright, at most 1500 px
        if brightness < 20:
            return Verdict(keep=False, reason=f"too dark ({brightness:.0f})")
        return Verdict(keep=True, scores={"brightness": brightness})
```

`JudgeInput` has `stem`, `working_file`, `kind`, `source_files` and the `scores` reported by
earlier tools of the step. A tool (or judge) may declare `requires_packages`,
`requires_programs` (executables on `PATH`) and `requires_models` (names from the model
catalogue); needs that depend on the options can be returned by an optional
`requirements_for(options)` method as a mapping with the keys `packages`, `programs` and
`models`, each a list or tuple of names. Plugins can add models by exposing a `ModelSpec` (or a list of them) under the
entry point group `nightlab.models`. Archive models (`.dtmodel`, described by `ArchiveMember`
entries) are not part of the plugin API: `ArchiveMember` is internal and is not exported from
`nightlab.plugin`. Call external programs with an argument list (never
through a shell) and a timeout.

The attribute `requires_pillow_features`, which the built-in `avif` tool uses, is internal and
not part of the plugin API.

`check_unknown_options(options, allowed)` from `nightlab.plugin` returns one error per unknown
option key, which is what `validate_options` usually needs first. Built-in tools in
`src/nightlab/tools/` are complete examples.

The plugin API has no version number and may change between releases; the CHANGELOG lists
such changes.

The attributes `uses_vlm` and `copies_files` and the methods `requirements_for_config` and
`target_names` (of the built-in import tools; a dry run calls it to check the input names)
are internal to the built-in tools and are not part of the plugin API: nightlab may change or
remove them, and a plugin should not rely on them.

## Runtime contract

What nightlab enforces while a step runs:

- A tool's `run` must write a new file of a supported kind directly into `out_dir` and return
  it; a file elsewhere, or a missing or unsupported one, fails the photo. A tool or judge that
  changes a file it was given (its input, or a source file) fails the photo with "modified its
  input"; for a group judge this fails every photo of the batch.
- An exception from a tool or a single judge fails only that photo: it is reported and stays at
  its step for the next run (the traceback is in `run.log` with `-v`). Only a full disk or a
  model server that cannot start or stops running ends the whole run.
- A tool whose `accepts` does not include the kind of the photo's file is skipped for that
  photo with a warning. A judge in that case keeps the photo with a warning.
- Judges of a step run in order, each over the photos the previous ones kept.
  `Verdict(keep=False)` rejects the photo at once: later judges never see it.
- A group judge must return a verdict for every photo it was given: a photo it leaves out
  fails, and stems it was not given are ignored. An exception from `judge_group` fails every
  photo of that batch; it is reported once (`judge X failed for N photos: ...`), and the
  photos are counted as errors.

See also: [README](../README.md) (pipeline and configuration), [tools.md](tools.md) (the
built-in tools), [internals.md](internals.md) (storage, safety and runs).

# nightlab

`nightlab` runs a folder of photos through a fixed, configurable post-processing
workflow and delivers finished JPEGs into a flat output folder. Every step can be
switched off, handed to a human (a *manual gate*) or run by one or more automatic
tools. The state of a job is nothing more than the files in its step folders, so a
run is resumable and idempotent and safe to start from a nightly timer.

- Out of the box: `nightlab run --input photos --output out` turns camera RAW files
  into improved JPEGs using only pip dependencies.
- Originals are never modified or deleted.
- Extensible through Python entry points.
- Everything stays on your machine: no network access, no telemetry.

## Install

```bash
uv sync                      # development checkout
uv tool install .            # or install the `nightlab` command
```

Python 3.11 or newer.

## Quick start

```bash
nightlab run --input ~/photos/trip --output ~/photos/trip-out
```

Photos are symlinked into `trip-out/.nightlab/01_import`, developed, and the finished
JPEGs land in `trip-out/`. Run the same command again (without `--input`) at any time:
only new work is done.

```
nightlab run   --output OUT [--input IN] [--config FILE] [--dry-run] [-v]
nightlab clean --output OUT [--yes]
nightlab tools
```

Exit codes: `0` success (photos waiting at a gate are fine), `1` error (bad config,
missing input, or at least one photo failed), `2` usage error.

## Workflow steps

| # | Step | Folder | Purpose | Default |
|---|---|---|---|---|
| 1 | `import` | `01_import` | bring source files into the job | `link` |
| 2 | `cull` | `02_cull` | select photos | `none` |
| 3 | `develop` | `03_develop` | RAW development (exposure, tones, noise) | `basic` |
| 4 | `local` | `04_local` | local adjustments | `clahe` |
| 5 | `style` | `05_style` | look (LUT, colour) | `none` |
| 6 | `retouch` | `06_retouch` | retouching | `none` |
| 7 | `crop` | `07_crop` | straighten / crop | `none` |
| 8 | `export` | `08_export` | final format, size, metadata | `jpeg` |
| 9 | `deliver` | output root | write finished files to the output folder | `copy` |

Step folders live in `OUT/.nightlab/`. A step value is `"none"` (pass through),
`"manual"` (a human gate), a tool name or a list of tool names run in order.
The configuration is a TOML file; the built-in default is
[`src/nightlab/default_pipeline.toml`](src/nightlab/default_pipeline.toml). It is copied
to `OUT/.nightlab/pipeline.toml` when the job is created and used for later runs.

### Built-in tools

| Tool | Step(s) | Behaviour |
|---|---|---|
| `link`, `copy` | import | symlink / copy supported files from the input folder |
| `basic` | develop | RAW to 16-bit TIFF: camera white balance, auto exposure (`target_key`), filmic curve, sRGB, ISO-dependent denoise |
| `clahe` | local, style | CLAHE on lightness, blended by `amount` (0-1) |
| `jpeg` | export | optional unsharp mask (`sharpen`), JPEG at `quality`, EXIF copied from the source files |
| `copy` | deliver | copy the finished file into the output folder (never overwrites) |

Options live in `[options.<tool>]` and are keyed by tool name only, so a tool used in two
steps (for example `clahe` in `local` and `style`) shares one option table.

`nightlab tools` lists everything installed, including plugins.

### Speed and memory

Expect roughly 20-30 s per 24 MP photo on an 8-core CPU,
mostly the non-local-means denoise for ISO above 400. Peak memory is about 2 GB per photo
(photos are processed one at a time).

## How it works

A photo is identified by its file name stem (`DSC00034`). `.ARW` + `.JPG` with the same
stem are one photo; the working file is the best kind available (RAW over TIFF over
JPEG), so a camera JPEG never reaches the output when a RAW exists. Photos that already
have a file in the output folder are *done* and never processed again; otherwise a
photo is picked up by the step after the highest step folder that contains it.

### Manual gates

Set a step to `"manual"` to review or edit photos by hand:

- `cull = "manual"`: browse the photos in `01_import` and copy, move or
  symlink the photos you want to keep into `02_cull`. Placing only the JPEG of a
  RAW+JPEG pair is enough; the RAW is developed.
- every other step set to `"manual"` (`develop`, `local`, `style`, `retouch`, `crop`,
  `export`): the photos waiting at the gate are turned into real files in the previous
  step folder (so editing can never touch an original through a link). Edit them in any program and save the result into the gate
  folder with the same file name stem.

Each gate folder contains `_NIGHTLAB_README.txt` with the number of waiting photos.
Run `nightlab run --output OUT` again after you have placed files.

### Safety

- One run or clean at a time per job (`.nightlab/run.lock`); a second process exits with
  an error.
- Ctrl+C or SIGTERM stops cleanly (exit 130 / 143), removes temporary files and writes a
  partial `report.json` with `"interrupted": true`. Leftovers of killed runs are swept
  at the start of the next run.

### Clean

`nightlab clean --output OUT` empties all step folders (keeps the folders,
`pipeline.toml`, `report.json`, `run.log` and the delivered photos). It never follows
symlinks and never touches anything outside `OUT/.nightlab/0X_*`. It asks for
confirmation (or requires `--yes` without a terminal) when photos are waiting at a gate
or `01_import` contains real files rather than links.

## Writing a plugin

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
)  # the stable plugin API (also: Tool, ImportTool, PhotoError)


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
camera JPEG of the photo, for metadata) and `logger`. Import tools define `name`,
`steps = {"import"}`, `needs_input` and `run_import(input_dir, import_dir, ctx)`.
The same tool name may exist for different steps; tools are resolved by (step, name).

## Development

```bash
uv run pytest                 # unit tests, no real photos needed
uv run ruff check . && uv run ruff format --check . && uv run mypy src
NIGHTLAB_TEST_RAW_DIR=/path/to/raws uv run pytest tests/integration   # optional
```

Unit tests generate synthetic images at runtime. For the optional integration test you
can use CC0 sample RAW files from <https://raw.pixls.us/>.

## Security & privacy

- Everything runs locally: nightlab makes no network connections and sends no telemetry.
  Your photos never leave your machine.
- Plugins are ordinary Python packages and run with your permissions. Install only plugins
  you trust.
- RAW decoding uses LibRaw through `rawpy`, a native library that parses complex files.
  Keep dependencies updated (`uv lock --upgrade`).
- `clean` never follows symlinks, only empties `.nightlab/0X_*` folders and never touches
  the input folder.
- Delivered files and `report.json` are created with the normal permissions of your
  umask (`0666 & ~umask`), so other users and services can read them as expected.

## Licence

MIT, see [LICENSE](LICENSE).

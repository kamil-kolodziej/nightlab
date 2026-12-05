# nightlab

`nightlab` runs a folder of photos through a fixed, configurable post-processing
workflow and delivers finished JPEGs into a flat output folder. Every step can be
switched off, handed to a human (a *manual gate*) or run by one or more automatic
tools. The state of a job is nothing more than the files in its step folders, so a
run is resumable and idempotent and safe to start from a nightly timer.

- Out of the box: `nightlab run --input photos --output out` turns camera RAW files
  into improved JPEGs. The default pipeline needs only Python packages: no models and no
  external programs (see [Dependencies & licences](#dependencies--licences)).
- Automatic culling: blurry photos and weaker shots of a burst are set aside, not deleted,
  and can be restored (see [Rejection](#rejection)).
- Originals are never modified or deleted.
- Extensible through Python entry points.
- Your photos stay on your machine and there is no telemetry. The only network access is
  downloading model files for tools that need one, and it can be switched off
  (see [Models](#models)).

## Install

nightlab runs on POSIX systems (Linux, macOS): it relies on `fcntl` locks, symlinks and hard
links. Windows is not supported.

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
nightlab run   --output OUT [--input IN] [--config FILE] [--dry-run] [--no-hints] [-v]
nightlab clean --output OUT [--yes]
nightlab tools
nightlab models list
nightlab models download [NAME ...] [--config FILE] [--all]
```

A run prints a summary table, followed by the photos rejected in this run and any hints:

```
step     tool         done  new  rejected  waiting  errors
import   link           12    -         0        -       0
cull     blur,series    10   10         2        -       0
...
rejected this run (2):
  DSC00031  cull/blur    blurry (sharpness 46 < 50)
  DSC00038  cull/series  series: alternative to DSC00037
rejected in total: 2 (see .nightlab/report.json; move a file from _rejected/ into its step folder to restore)
```

Exit codes: `0` success (photos waiting at a gate are fine), `1` error (bad config,
missing input, or at least one photo failed), `2` usage error.

## Workflow steps

| # | Step | Folder | Purpose | Default |
|---|---|---|---|---|
| 1 | `import` | `01_import` | bring source files into the job | `link` |
| 2 | `cull` | `02_cull` | select photos | `blur`, `series` |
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
| `blur` | cull | judge: rejects photos that are blurry everywhere (see [Rejection](#rejection)) |
| `series` | cull | group judge: keeps the best shot(s) of a burst and rejects the alternatives |
| `basic` | develop | RAW to 16-bit TIFF: camera white balance, auto exposure (`target_key`), filmic curve, sRGB, ISO-dependent denoise |
| `clahe` | local, style | CLAHE on lightness, blended by `amount` (0-1) |
| `jpeg` | export | optional unsharp mask (`sharpen`), JPEG at `quality`, EXIF copied from the source files (including GPS unless `gps = "strip"`) |
| `copy` | deliver | copy the finished file into the output folder (never overwrites) |

Tools that evaluate photos instead of changing them are called *judges*; `nightlab tools`
shows each tool's type (`tool`, `judge` or `import`). A step may list judges and
processing tools together, for example `cull = ["blur", "series"]`. The tools of a step run
one after the other across all photos of the run, so a judge sees the results of the
tools before it.

Options live in `[options.<tool>]` and are keyed by tool name only, so a tool used in two
steps (for example `clahe` in `local` and `style`) shares one option table.

`nightlab tools` lists everything installed, including plugins.

#### `blur`

Scores `sharpness` (the 90th percentile of the Laplacian variance over an 8x8 grid of tiles
of a preview with a long side of 1500 px, taken from the first source that is at least that
large (camera JPEG, working file, embedded RAW thumbnail, half-size RAW decode), so a sharp subject in front of a soft background
counts as sharp) and rejects photos below a threshold. Options:

- `strictness = "low" | "medium" | "high"` (default `"low"`: only obvious cases) sets the
  threshold to 50, 80 or 120;
- `threshold = <number>` overrides the strictness.

#### `series`

Photos taken at most `gap_seconds` apart (default 2.0, from the EXIF capture time with
sub-seconds; an invalid offset counts as no offset) whose perceptual hash differs by at most
`hash_distance` (default 12) from the *first* photo of the series form a series, and a series
never lasts longer than `max_span_seconds` (default 10) after its first photo, so a slowly
changing scene does not chain into one endless series. Photos without a (readable) capture
time are never grouped. In each series the best `keep`
photos (default 1) stay; the others are rejected with the reason
`series: alternative to <best photo>`. The ranking is lexicographic over `rank_by`
(default `["eyes_open", "sharpness"]`) using the scores of earlier tools; a score missing
for any photo of the series is not used, and if nothing is left `series` measures the
sharpness itself. It reports `series_id` and `series_size` for photos in a series.

### Rejection

A judge that rejects a photo does not delete anything. The photo is linked into a
`_rejected/` folder inside the step folder (for example `OUT/.nightlab/02_cull/_rejected/`):
its working file and, when `cull` rejects a RAW, also its camera JPEG, as symlinks to the real
files. A rejected
photo is never processed or delivered, and it is not evaluated again on later runs.

```
OUT/.nightlab/02_cull/
  DSC00035.ARW -> /photos/DSC00035.ARW
  _rejected/
    DSC00031.ARW -> /photos/DSC00031.ARW
    DSC00031.JPG -> /photos/DSC00031.JPG
```

- **Restore a photo:** move (or copy) one of its files from `_rejected/` into the step
  folder, e.g. `02_cull/`. The photo counts as having passed that step, the remaining
  tools of the step are skipped for it, and the next run continues with the following
  step. For `cull`, either the RAW or the JPEG is enough; the RAW is developed.
- A restore by *copy* leaves the files in `_rejected/` until `nightlab clean`; the photo
  counts as restored because it also has a file in the step folder.
- **Evaluate again:** delete the photo's files from `_rejected/`. It becomes a candidate
  again, so a changed `strictness` or `threshold` takes effect for it.
- `nightlab clean` empties `_rejected/` together with the other step folders.
- The reason, scores and time of every rejection are in
  `.nightlab/report.json` (see below).

### Report and hints

Every run rewrites `OUT/.nightlab/report.json` (atomically):

- `last_run`: start and finish time, `dry_run`, `interrupted`, the table of steps
  (including `rejected` per step), errors, warnings, hints and the scores of every
  evaluated photo;
- `rejected`: the current set of rejected photos with step, tool, reason, scores and time.
  It follows the folders: photos you restore or delete from `_rejected/` disappear on the
  next run. If the report was lost, rejected photos are listed with the reason
  `unknown (report lost)`.

A dry run (`--dry-run`) does not run judges or tools: for steps with judges it counts the
candidates as `new` and shows `?` in the `rejected` column.

Tools can attach short **hints** to photos (for example "ISO 6400: strong denoise
applied"). They are stored in the report and printed after the table (at most 10 lines per
list). Configure them in the pipeline file:

```toml
[hints]
enabled = true                 # false: hints are neither stored nor printed
steps = ["cull", "local"]      # optional: only hints of these steps (default: all)
```

`nightlab run --no-hints` only suppresses printing. Scores are always stored.

### Models

Some tools need a model file (a neural network, for example). The default pipeline needs
none; tools that do declare it, and nightlab handles it before the run starts:

- `nightlab models list` shows the known models with size, licence and whether they are in
  the cache.
- `nightlab models download [NAME ...]` downloads models; without names, those that the
  pipeline given by `--config` (default: the built-in one) needs. `--all` downloads every
  known model.
- `nightlab run` downloads missing models of the configured tools first, before it creates
  or changes anything. `--dry-run` only reports what would be downloaded and never downloads.
  Models are never downloaded while photos are processed.
- **Cache:** `$NIGHTLAB_MODELS_DIR`, else `$XDG_CACHE_HOME/nightlab/models`, else
  `~/.cache/nightlab/models`; one folder per model.
- **Safety:** only HTTPS (also after redirects), a size limit of 1.1 times the pinned size,
  a pinned SHA-256 that is verified, an atomic rename into the cache and a lock against
  concurrent downloads. A model that fails verification is deleted.
- **Offline:** with `[models] offline = true` in the pipeline or `NIGHTLAB_OFFLINE=1` in the
  environment nightlab makes no network connection at all. A run whose tools need a model
  that is not cached then stops before starting and tells you to run
  `nightlab models download NAME` while online.

Only model files are downloaded; photos, file names and metadata are never sent anywhere.

Tools can also declare Python packages (an optional extra, for example
`uv sync --extra ai` or `pip install "nightlab[ai]"`) and external programs they need.
These requirements are checked before the run; a missing one is a configuration error that
names what to install.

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
  partial `report.json` with `"interrupted": true` (the list of rejected photos is kept). Leftovers of killed runs are swept
  at the start of the next run.

### Clean

`nightlab clean --output OUT` empties all step folders (keeps the folders,
`pipeline.toml`, `report.json`, `run.log` and the delivered photos). It never follows
symlinks and never touches anything outside `OUT/.nightlab/0X_*`. It asks for
confirmation (or requires `--yes` without a terminal) when photos are waiting at a gate,
`01_import` contains real files rather than links, or any step folder (including
`_rejected/`) holds real files of photos that have not been delivered yet (hand-edited
files and materialised copies may be your only copy of an edit).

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
camera JPEG of the photo, for metadata), `logger`, and two methods to report back:
`ctx.add_score(name, value)` and `ctx.add_hint(text)`. (Group judges report scores and hints
through their `Verdict`s only; the context of a group call belongs to no photo.) Import tools define `name`,
`steps = {"import"}`, `needs_input` and `run_import(input_dir, import_dir, ctx)`.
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
catalogue). Plugins can add models by exposing a `ModelSpec` (or a list of them) under the
entry point group `nightlab.models`. Call external programs with an argument list (never
through a shell) and a timeout.

## Development

```bash
uv run pytest                 # unit tests, no real photos needed
uv run ruff check . && uv run ruff format --check . && uv run mypy src
NIGHTLAB_TEST_RAW_DIR=/path/to/raws uv run pytest tests/integration   # optional
```

Unit tests generate synthetic images at runtime. For the optional integration test you
can use CC0 sample RAW files from <https://raw.pixls.us/>.

## Security & privacy

- **GPS location is copied into the delivered JPEGs by default** (the output is meant for your
  private library). Before you share photos, strip it: set `gps = "strip"` in
  `[options.jpeg]` of the pipeline, or remove it afterwards (for example with
  `exiftool -gps:all= photo.jpg`).
- Everything runs locally and nightlab sends no telemetry. The only network access is
  downloading model files from their pinned HTTPS URLs (checksum verified), which happens
  only when a configured tool needs a model that is not cached, and never in offline mode.
  Your photos, file names and metadata never leave your machine.
- Plugins are ordinary Python packages and run with your permissions. Install only plugins
  you trust.
- Images with more than 200 megapixels (`nightlab.tools.imageio.MAX_PIXELS`) are refused
  before they are decoded, and decompression-bomb warnings of Pillow are errors.
- A tool or judge that changes a file it was given (for example through a symlink to an
  original) fails the photo with "modified its input".
- Control characters in file names, reasons and messages are escaped on the console;
  `report.json` keeps the raw values. Stale temporary files are swept by exact name pattern only.
- Model downloads go to a cache folder that only you can read (`0700`).
- RAW decoding uses LibRaw through `rawpy`, a native library that parses complex files.
  Keep dependencies updated (`uv lock --upgrade`).
- `clean` never follows symlinks, only empties `.nightlab/0X_*` folders and never touches
  the input folder.
- Delivered files and `report.json` are created with the normal permissions of your
  umask (`0666 & ~umask`), so other users and services can read them as expected.

## Dependencies & licences

The base install needs only Python packages. Optional parts are marked.

| Component | Used for | Licence |
|---|---|---|
| `rawpy` (bundles LibRaw) | RAW decoding | MIT; LibRaw is LGPL-2.1 / CDDL-1.0 |
| `numpy` | arrays | BSD-3-Clause |
| `opencv-python-headless` | image processing | Apache-2.0 |
| `pillow` | JPEG reading and writing | MIT-CMU (HPND) |
| `exifread` | reading EXIF | BSD-3-Clause |
| `imagehash` (with `scipy`, `PyWavelets`) | perceptual hash for `series` | BSD-2-Clause (BSD-3-Clause, MIT) |
| `onnxruntime` (extra `ai`) | model-based tools; no built-in tool of this version needs it | MIT |
| external programs (for example darktable, exiftool) | optional; only for tools that declare them | see the program |
| model files | none are used by the built-in tools yet; `nightlab models list` shows each model's licence | per model |

| Built-in tool | Python packages | Extra | External program | Model |
|---|---|---|---|---|
| `link`, `copy`, `basic`, `clahe`, `jpeg` | base install | - | - | - |
| `blur` | base install | - | - | - |
| `series` | base install (`imagehash`) | - | - | - |

Licences are quoted from the packages' metadata; check the upstream projects for the
authoritative text.

## Licence

MIT, see [LICENSE](LICENSE).

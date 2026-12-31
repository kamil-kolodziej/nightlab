# nightlab

`nightlab` runs a folder of photos through a fixed, configurable post-processing workflow
and delivers finished JPEGs into a flat output folder. Every step can be switched off,
handed to a human (a *manual gate*) or run by one or more automatic tools. The state of a
job is the files in its step folders and a list of the input files it has imported, so a run
is resumable, idempotent and safe to start from a nightly timer.

- Out of the box it turns camera RAW files into improved JPEGs. The default pipeline needs
  only Python packages: no models, no external programs, no GPU.
- Automatic culling: blurry or badly exposed photos, closed eyes, duplicates and weaker
  shots of a burst are set aside, not deleted, and can be restored.
- Optional AI tools on the CPU: face-aware sharpness, eye state, sky, face lighting,
  aesthetic scores, AI raw denoise.
- Optional heavy path: a local vision-language model judges the photos and suggests the
  corrections, which deterministic tools then apply.
- Originals are never modified or deleted. Photos never leave your machine and there is no
  telemetry; the only network access is downloading model files, and it can be switched off.
- Extensible through Python entry points.

## Install

POSIX only (Linux, macOS; it relies on `fcntl` locks, symlinks and hard links), Python 3.11
or newer.

```bash
uv tool install .            # the `nightlab` command
uv sync                      # or a development checkout
uv sync --extra ai           # add onnxruntime for the AI tools
```

Optional programs, only for the tools that need them (see the "Needs" column below), come
from your system package manager, for example `sudo apt install libimage-exiftool-perl
darktable` or `brew install exiftool`. `exiftool` must be 12.38 or newer: check with
`exiftool -ver`. `llama-server` is part of [llama.cpp](https://github.com/ggml-org/llama.cpp)
(a release build or `brew install llama.cpp`). nightlab looks `darktable-cli` and
`llama-server` up on the `PATH` (`llama-server` is not needed with a `[vlm] endpoint`);
install darktable so that `darktable-cli` is there.

## Quick start

```bash
nightlab run --input ~/photos/trip --output ~/photos/trip-out
```

Photos are symlinked into `trip-out/.nightlab/01_import`, developed, and the finished JPEGs
land in `trip-out/`. Run the same command again (with or without `--input`) at any time: only
new work is done. Photos added to `~/photos/trip` later are imported by the next run and go
through all steps; photos imported before (delivered, rejected, removed from the job or
emptied by `clean`) are never imported again. Only the top level of the input folder is read:
subfolders and hidden files are ignored. While it works, `nightlab run` shows one progress
line on stderr (step, photo n of N, elapsed time, estimate; on a terminal redrawn in place,
otherwise a plain line every 30 seconds; it changes when photos leave a step, so it can stand
still during a long judge pass). More in
[docs/internals.md](docs/internals.md#runs-interrupts-and-input-files).

```
nightlab run   --output OUT [--input IN] [--config FILE] [--dry-run] [--no-hints] [-v]
nightlab compare --output OUT [--dest DIR]       # before/after sheets, by default in OUT-compare
nightlab clean --output OUT [--yes]
nightlab tools                                   # installed tools, including plugins
nightlab models list
nightlab models download [NAME ...] [--config FILE] [--all]
```

A run prints a summary table, the photos rejected in this run and any hints:

```
step     tool         done  new  rejected  waiting  errors
import   link           12   12         0        -       0
cull     blur,series    10   10         2        -       0
...
rejected this run (2):
  DSC00031  cull/blur    blurry (sharpness 46 < 50)
  DSC00038  cull/series  series: alternative to DSC00037
```

Exit codes: `0` success (photos waiting at a gate are fine), `1` error (bad config, missing
input, or at least one photo failed), `2` usage error, `130` / `143` interrupted (Ctrl+C,
SIGTERM). An interrupted run cleans up and writes a partial report.

A failure of one photo (a tool raises, a file is unreadable) is reported, counted in the
`errors` column and gives exit code 1, but the run goes on with the other photos. The failed
photo stays at its step and is tried again by the next run. Only a full disk, a `llama-server`
that cannot be started or stops running during the run, and an interrupt stop the whole run.

## Configuration

| # | Step | Folder | Purpose | Default |
|---|---|---|---|---|
| 1 | `import` | `01_import` | bring source files into the job | `link` |
| 2 | `cull` | `02_cull` | select photos | `blur`, `series` |
| 3 | `develop` | `03_develop` | RAW development | `basic` |
| 4 | `local` | `04_local` | local adjustments | `clahe` |
| 5 | `style` | `05_style` | look (LUT, colour) | `none` |
| 6 | `retouch` | `06_retouch` | retouching | `none` |
| 7 | `crop` | `07_crop` | straighten / crop | `none` |
| 8 | `export` | `08_export` | final format, size, metadata | `jpeg` |
| 9 | `deliver` | output root | write finished files to the output folder | `copy` |

The pipeline is a TOML file; the built-in default is
[`src/nightlab/default_pipeline.toml`](src/nightlab/default_pipeline.toml). When a job is
created it is copied to `OUT/.nightlab/pipeline.toml` and used by later runs. A step is
`"none"` (pass through; also what a step left out of `[steps]` means), `"manual"` (a human
gate), a tool name, or a list of tools run in order.

- **`none`** does no work and does no conversion: the photo's working file is passed on to the
  next step unchanged. It follows that `develop = "none"` is refused before the run when an
  export tool follows, even for JPEG-only input and even after a manual `cull`, unless a
  later manual step comes before the export: the kind check below assumes a RAW photo, which
  `export` could not take.
- **A list** runs its tools in order, each on the output of the previous one (judges pass the
  file on and only add scores).
- **Configuration errors** stop `nightlab run` before anything changes (exit code 1), for
  example: an empty list, `"none"` or `"manual"` inside a list, `import` as a list or
  `"none"`, `deliver` as `"none"` or `"manual"`, and a file kind that `export` or `deliver`
  cannot take. That kind is checked for a RAW photo; a manual `cull` does not change it,
  while a later manual step may (the file you save there can be of another kind).
  Elsewhere a mismatch is found only at run time: a processing tool that does not accept the
  kind of the photo's file is skipped with a warning, and a judge that does not accept it
  keeps the photo with a warning.

If that copy is missing from an existing job (deleted by hand, a broken sync), `nightlab run`
refuses the job (also with `--dry-run`) with an error and exit code 1 and changes nothing,
instead of running it with the default pipeline. Pass the pipeline with `--config FILE` (it is
used for that run; the copy is not recreated), or put the file back at
`OUT/.nightlab/pipeline.toml`.

`--config FILE` on an existing job applies to that run only; the copy in the job is not
updated. Editing the copy affects only photos that have not yet passed a step; photos that
already have a file in a later step folder are not processed again by the steps before it.

Options live in `[options.<tool>]`, keyed by tool name only: a tool used in two steps shares
one table (`import = "copy"` and `deliver = "copy"` both read `[options.copy]`, each only its
own keys). An unknown key is a configuration error.

```toml
[steps]
import  = "link"
cull    = ["blur", "exposure", "eyes", "duplicates", "series"]
develop = "basic"
local   = ["face_light", "sky", "clahe"]
crop    = "level"
export  = "jpeg"
deliver = "copy"

[options.link]
rename = "date"          # YYYYMMDD-HHMMSS-<original name>

[options.jpeg]
max_side = 3000
metadata = "exiftool"
```

### Built-in tools

*Judges* evaluate photos and never change them. The tools of a step run one after the other
across all photos, so a judge sees the scores of the tools before it: put `eyes` or
`aesthetic` before `series` or `duplicates` so their scores pick the best shot. All options
and how each tool works: [docs/tools.md](docs/tools.md).

| Tool | Step(s) | What it does | Needs |
|---|---|---|---|
| `link`, `copy` | import | symlink / copy the photos; optional `rename = "date"` | - |
| `blur` (default) | cull | rejects photos that are blurry everywhere; checks the largest face if `yunet` is available | `yunet` (optional) |
| `exposure` | cull | rejects extreme over- or underexposure, hints at moderate clipping | - |
| `eyes` | cull | rejects photos whose main face has both eyes closed | `ai`, 3 models |
| `duplicates` | cull | near-identical frames regardless of time: keeps the best | - |
| `series` (default) | cull | keeps the best shot of a moment (frames seconds apart or one camera burst) | exiftool (optional) |
| `aesthetic` | cull | aesthetic score 1-10 for ranking; rejects only if asked | `ai`, 1 model |
| `basic` (default) | develop | RAW to 16-bit TIFF: lens correction, white balance, auto exposure (weighted by faces if the `yunet` model is installed), filmic curve, denoise (built-in or AI) | `lensfunpy`; `ai` + 1 model for AI denoise |
| `darktable` | develop | RAW to 16-bit TIFF with `darktable-cli`, optionally a style or the RAW's sidecar | `darktable-cli` |
| `nafnet` | develop | RGB denoise (for JPEGs or as an extra pass) | `ai`, 1 model |
| `adjust` | develop, local, style, retouch | fixed global adjustments (exposure, white balance, contrast, tones, saturation) | - |
| `clahe` (default) | local, style | local contrast on lightness | - |
| `face_light` | local | lifts dark faces gently | 1 model |
| `sky` | local | darkens the sky and adds contrast there only | `ai`, 1 model |
| `lut` | style | 3D LUT from a `.cube` file | - |
| `level` | crop | straightens a tilted horizon and crops the borders | - |
| `vlm_judge` | cull | the model scores quality and rejects closed eyes | `llama-server`, 2 models |
| `vlm_series` | cull | the model picks the best shot of each moment, keeps different scenes | `llama-server`, 2 models |
| `vlm_edit` | develop | the model suggests the `adjust` parameters | `llama-server`, 3 models |
| `vlm_local` | local | the model proposes region edits, masked by SAM 2.1 or soft boxes | `llama-server`, 3-4 models, `ai` for SAM |
| `vlm_crop` | crop | the model proposes a crop and confirms or vetoes the level correction | `llama-server`, 2 models |
| `jpeg` (default), `webp`, `avif` | export | resize, sharpen, encode; EXIF copied, GPS kept unless `gps = "strip"` | exiftool (optional) |
| `copy` (default) | deliver | copy into the output folder, never overwrite | - |

`ai` is the Python extra (`uv sync --extra ai`); models are downloaded by nightlab (see
[Models](#models)).

### Known limitations

Found on a mixed test set with 0.4.1, to be improved:

- `level` misses soft horizons (sea, haze): such photos stay unrotated with the hint
  `horizon not detected`.
- `blur` can reject photos with little fine detail (fog, intentional bokeh, a small subject
  on a plain background). Set a lower `threshold`, or restore them (see below).
- `duplicates` ranks by sharpness of the preview, so a recompressed, smaller copy can win over
  the original.

## Rejection

A rejected photo is not deleted: its files are linked into `_rejected/` inside the step
folder, it is not processed further and not evaluated again on later runs.

```
OUT/.nightlab/02_cull/
  DSC00035.ARW -> /photos/DSC00035.ARW
  _rejected/
    DSC00031.ARW -> /photos/DSC00031.ARW
    DSC00031.JPG -> /photos/DSC00031.JPG
```

- **Restore:** move (or copy) one of its files from `_rejected/` into the step folder and run
  again. It counts as having passed the step. For `cull` the RAW or the JPEG is enough; the
  RAW is developed.
- **Evaluate again:** delete its files from `_rejected/`, for example after changing a
  `strictness`.
- Reason, scores and time of every rejection are in `.nightlab/report.json`.

## Manual gates

- `cull = "manual"`: browse `01_import` and copy, move or symlink the photos you want to keep
  into `02_cull` (the JPEG of a RAW+JPEG pair is enough).
- Any later step set to `"manual"`: the waiting photos are turned into real files in the
  previous step folder (never links to originals). Edit them in any program and save the
  result into the gate folder with the same file name stem.

Each gate folder contains `_NIGHTLAB_README.txt` with the number of waiting photos. Run
`nightlab run --output OUT` again after placing files.

A photo is identified by its file name stem: `DSC00034.ARW` and `DSC00034.JPG` are one photo,
names that differ only in letter case (`IMG_1`, `img_1`) are refused when the job is created
and when a later run finds such a name among the new input files, and the RAW is preferred
over a TIFF or JPEG. A photo with a file in the output folder is done (a file whose name differs only in letter
case, `img_1.jpg` for `IMG_1`, counts, and nothing is overwritten); otherwise it continues
after the highest step folder that holds it.

## Local vision-language model

The `vlm_*` tools ask a vision-language model running on your machine
(Qwen3-VL-8B through llama.cpp). The model only judges and decides; deterministic tools
change the pixels. Every `vlm_*` tool has a light alternative (`blur`/`exposure`/`eyes`,
`series`, `basic` + `adjust`, `face_light`/`sky`/`clahe`, `level`), and the default pipeline
uses only those.

1. Install `llama-server` from llama.cpp (a Vulkan or CUDA build for GPU use) and
   `uv sync --extra ai`.
2. Get [`examples/pipeline-vlm.toml`](https://github.com/kamil-kolodziej/nightlab/blob/main/examples/pipeline-vlm.toml)
   (it is not part of the installed package) and download its models once, about 7 GB:
   `nightlab models download --config pipeline-vlm.toml`.
3. `nightlab run --input photos --output out --config pipeline-vlm.toml`.

nightlab starts one `llama-server` per run on `127.0.0.1` with a random API key, only when a
question is not already in the cache, and stops it at the end, also on errors and
interrupts.

```toml
[vlm]
model = "qwen3-vl-8b-q4km"     # catalogue name (the model and its projector)
gpu_layers = 99                # layers on the GPU; 0 = CPU only
context = 8192
threads = 8
timeout = 300                  # seconds per request
preview_side = 1280            # long side of the previews sent to the model
# endpoint = "http://127.0.0.1:8080"   # an already running server (loopback only)
# api_key_env = "MY_VLM_KEY"            # environment variable with its API key
```

- **Answers** are JSON constrained by a schema and checked again (types, ranges), at
  temperature 0 with a fixed seed. An invalid or late answer is asked again up to two times,
  then the tool falls back to its non-model behaviour. Every retry and fallback is shown: in
  the `vlm problems` list on the console, the `vlm` column of the summary and
  `last_run.vlm` in the report. `last_run.applied` lists the parameters actually applied,
  with the model's reasons.
- **Cache:** valid answers are stored in `OUT/.nightlab/vlm-cache/`, so a re-run never asks
  again. Prompts are versioned and the version is part of the cache key: `vlm_judge` (4),
  `vlm_series` (4), `vlm_edit` (6), `vlm_local` (3), `vlm_crop` (3).
- **Skin guard:** `vlm_edit`, `vlm_local` (and `adjust` with `skin_guard = true`) measure the
  skin colour of every face before and after the edit and scale the colour edits back if
  skin would turn orange or leave the natural range (`vlm_local` scales only the region edits
  that reach a face). It needs the `yunet` model.
- **Time** with an 8 GB GPU and an 8-core CPU: about 10 s to start the model, 5-15 s per
  question, one to two minutes of AI raw denoise per 24 MP RAW. Expect one to three minutes
  per RAW photo, a few hundred photos in a night.

Details of each tool, the skin guard and the server handling:
[docs/tools.md](docs/tools.md#local-vision-language-model).

## Report and hints

Every run rewrites `OUT/.nightlab/report.json`: `last_run` (times, the step table, errors,
warnings (including those of the input rescan), hints, scores of every evaluated photo, applied parameters, VLM statistics) and
`rejected` (the current set of rejected photos, kept in step with the `_rejected/` folders).
The layout of `report.json` is internal and may change between versions; do not build scripts
on its keys.
`--dry-run` runs no processing tools and writes nothing; steps with judges show `?` as rejected.
It refuses the same input name clashes as a real run (names that clash after
`rename = "date"` or differ only in letter case), with the same message and exit code 1.
A dry run is a forecast, not a copy of the real report:

- Intermediate steps may show `done` in a dry run, while the report of the real run shows 0
  there after delivery, because the real run removes the intermediate files of delivered
  photos (see `clean_delivered` under storage).
- The number of photos imported can be higher in a dry run than in the real run: it counts
  every photo that would be imported, while the real run does not count an entry that is
  already in the import folder.

Tools attach short hints to photos, for example `ISO 6400: strong denoise applied`.
`--no-hints` only stops printing them; to change what is stored:

```toml
[hints]
enabled = true                 # false: hints are neither stored nor printed
steps = ["cull", "local"]      # optional: only hints of these steps
```

## Before/after sheets

```bash
nightlab compare --output ~/photos/trip-out        # writes ~/photos/trip-out-compare/
```

`nightlab compare` writes one JPEG sheet per photo and an `index.html` to open in a browser. On the
left is the camera's picture (its JPEG, or the preview embedded in the RAW) with the EXIF data, on the
right the result with the corrections that `report.json` lists for it, such as the exposure gain, the
lens profile really used and the hints. Rejected photos show the dimmed original with the reason;
photos without a result are listed with their error. Tools that report no parameters (`clahe`, for
example) are named only in the list of steps at the top of the page.

- It only reads the job and the photos and needs no model or external program. Run it before
  `clean`, which removes the links to the originals.
- `--dest` must be a new or empty folder, or one that an earlier `compare` made: there it replaces
  its own files and never deletes any. A folder inside `OUT`, the input folder and a folder that
  holds originals are refused, so a later run never takes a sheet for a photo.
- The exit code is 1 if a picture could not be read (its sheet says why); the others are still made.
- Colour profiles are not converted: a wide-gamut photo looks paler than in a photo viewer.

## Models

The default pipeline needs no model. Tools that need one declare it, and `nightlab run`
downloads what is missing before it changes anything (never while photos are processed).

| Model | Used by | Size | Licence |
|---|---|---|---|
| `yunet` (face detection) | `blur` (optional), `eyes`, `face_light`, skin guard | 0.2 MB | MIT |
| `face-landmarks`, `face-blendshapes` (MediaPipe) | `eyes` | 4.9 + 1.9 MB | Apache-2.0 |
| `segformer-b0-ade` (SegFormer-B0, ADE20K) | `sky` | 15 MB | NVIDIA Source Code License (non-commercial) |
| `nima-mobilenet` (NIMA) | `aesthetic` | 12.9 MB | Apache-2.0 (weights by idealo) |
| `rawdenoise-nind` (RawNIND UtNet2) | `basic` with `denoise = "nind"` | 58 MB | GPL-3.0 |
| `rawdenoise-okeinla` (Okeinla) | `basic` with `denoise = "okeinla"` | 109 MB | GPL-3.0-only (NAFNet part MIT) |
| `denoise-nafnet` (NAFNet, SIDD) | `nafnet` | 108 MB | MIT |
| `sam21-small` (SAM 2.1 Hiera small) | `vlm_local`, `sky` and `face_light` with SAM | 170 MB | Apache-2.0 (SA-1B data is research-only) |
| `qwen3-vl-8b-q4km` + `qwen3-vl-8b-mmproj-f16` (GGUF) | `vlm_*` | 5.0 + 1.2 GB | Apache-2.0 |

All are ONNX files run on the CPU by onnxruntime, except Qwen3-VL (GGUF, run by
`llama-server`, usually on the GPU). They come from pinned URLs (opencv_zoo, Hugging Face and
[darktable-ai](https://github.com/darktable-org/darktable-ai) releases; Okeinla from its
nightly pre-release) and are verified by SHA-256.

- **Cache:** `$NIGHTLAB_MODELS_DIR`, else `$XDG_CACHE_HOME/nightlab/models`, else
  `~/.cache/nightlab/models`.
- **Offline:** `[models] offline = true` or `NIGHTLAB_OFFLINE=1`: no network at all; a run that
  needs a missing model stops before it starts.
- `nightlab models download` without names downloads what the `--config` pipeline needs;
  `--all` downloads everything.

## Storage

A processing step writes a full-size 16-bit TIFF per photo (about 125 MB for 24 MP,
compressed). By default only the latest one is kept:

```toml
[storage]
keep_intermediates = false   # true: keep the files of every step
clean_delivered = true       # remove a photo's intermediate files once it is delivered
tiff_compression = "deflate" # lossless; "lzw" or "none"
min_free_gb = 5              # stop the run when less is free (0: no minimum)
```

| Setting | While a photo is in progress | After delivery |
|---|---|---|
| default | one TIFF, two or three during a step | the JPEG only (5-10 MB) |
| `clean_delivered = false` | one TIFF | one TIFF + JPEG |
| `keep_intermediates = true` | one TIFF per processing step | the same, plus the JPEG |

Only files that nightlab itself wrote are deleted, never files you placed or restored,
anything in `01_import` or `02_cull`, or originals, and it never follows symlinks. The only
links it removes are those left dangling by its own deletions (see
[docs/internals.md](docs/internals.md#storage-cleanup)). A disk that runs out of space
stops the run with a partial report; run again after freeing space.

To get an earlier result back, put a file with the same stem into the step folder you want
to continue from. To redo a photo, delete its file in the output folder and any file of it
you placed in a step folder, and run again. With `clean_delivered = false` or
`keep_intermediates = true` nightlab keeps its own files of delivered photos: delete all
files and links of the photo in `03_develop` to `08_export` as well, otherwise the kept
result is delivered again and no step runs.

## The run log

`OUT/.nightlab/run.log` collects what every run logged (`-v` adds debug lines). The log is
rotated daily: the first run on a new day moves the old file to `run.log.YYYY-MM-DD`, and
the start of every run deletes those files whose date is more than 30 days ago, so about 30
days of logs are kept. A file of an idle job is deleted at the start of its next run. `clean`
leaves all of them.

## Clean

`nightlab clean --output OUT` empties the step folders and the model answer cache; it keeps
`pipeline.toml`, `report.json`, `run.log`, the list of imported input files (`input.json`) and
the delivered photos. `clean` ends a job for the photos it holds: those not delivered drop
out, and `--input` does not bring them back, because their names stay in `input.json`. A
cleaned job imports only photos added to the input folder afterwards; to process the same
photos again, create a new job. It asks for confirmation
(or `--yes`) when the step folders hold real files that may be your only copy of an edit.

## Security & privacy

- **GPS location is kept in delivered JPEGs** (they are meant for your private library). Set
  `gps = "strip"` in `[options.jpeg]` before sharing, or use `exiftool -gps:all= photo.jpg`.
- Photos, file names and metadata never leave the machine. The VLM server listens on loopback
  only and an external `endpoint` must be a loopback address. Models are downloaded only over
  HTTPS from pinned URLs with checksums, never during a run.
- One run or clean at a time per job (`.nightlab/run.lock`). A tool that changes its input
  file fails the photo. External programs are started without a shell and with timeouts.
- Images above 120 MP are refused before decoding (`nightlab.limits.MAX_PIXELS`).
- Plugins and RAW decoding (LibRaw through `rawpy`) run native or third-party code with your
  permissions: install only plugins you trust and keep dependencies updated.

More: [docs/internals.md](docs/internals.md).

## Speed

The default pipeline takes about 20-30 s per 24 MP photo on an 8-core CPU, mostly the
denoise above ISO 400, with about 2 GB peak memory (one photo at a time). The AI raw
denoise adds one to two minutes per photo on the CPU; the other model tools take a few
seconds. The AI raw denoise of `basic` holds about 65-85 bytes per pixel at peak (1.6-2 GB
for 24 MP). Files above 60 MP are not given to the AI denoisers: `basic` falls back to the
built-in `nlm` denoise with a hint (this includes 61 MP files such as those of the Sony A7R
IV), and `nafnet` fails the photo.

## Dependencies & licences

The base install needs only Python packages; the "Needs" column above shows what each tool
adds.

| Component | Used for | Licence |
|---|---|---|
| `rawpy` (bundles LibRaw) | RAW decoding | MIT; LibRaw LGPL-2.1 / CDDL-1.0 |
| `numpy` | arrays | BSD-3-Clause |
| `opencv-python-headless` | image processing, YuNet face detection | Apache-2.0 |
| `pillow` (11.3+) | JPEG, WebP, AVIF | MIT-CMU (HPND) |
| `exifread` | reading EXIF | BSD-3-Clause |
| `imagehash` (with `scipy`, `PyWavelets`) | perceptual hashes | BSD-2-Clause (BSD-3-Clause, MIT) |
| `lensfunpy` (bundles lensfun) | lens correction | MIT; lensfun LGPL-3.0, database CC-BY-SA-3.0 |
| `onnxruntime` (extra `ai`) | ONNX models | MIT |
| `llama-server` (optional program) | `vlm_*` tools | MIT |
| `darktable-cli` (optional program) | `darktable` | GPL-3.0 |
| `exiftool` 12.38+ (optional program) | metadata copy, burst information | Perl Artistic License / GPL |

The `mediapipe` package is deliberately not used: it would pull in a second OpenCV build. The
SegFormer model is for non-commercial use only; everything else allows private and
commercial use. Check the upstream projects for the authoritative licence texts.

## Writing a plugin

Tools are Python classes registered under the entry point group `nightlab.tools`; see
[docs/plugins.md](docs/plugins.md).

## Development

```bash
scripts/check.sh              # ruff check, ruff format, mypy, pytest (what CI runs)
uv run pytest                 # unit tests only, no real photos needed
NIGHTLAB_TEST_RAW_DIR=/path/to/raws uv run pytest tests/integration   # optional
```

`scripts/check.sh` stops at the first failing check, exits with its status and ends with a
`check: OK` or `check: FAILED` line. A pipe hides that status (`scripts/check.sh | tail` exits
with `tail`'s), so use `set -o pipefail` or redirect the output to a file.

CC0 sample RAW files for the integration test: <https://raw.pixls.us/>. Changes:
[CHANGELOG.md](CHANGELOG.md).

## Licence

MIT, see [LICENSE](LICENSE).

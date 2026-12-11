# nightlab

`nightlab` runs a folder of photos through a fixed, configurable post-processing workflow
and delivers finished JPEGs into a flat output folder. Every step can be switched off,
handed to a human (a *manual gate*) or run by one or more automatic tools. The state of a
job is nothing more than the files in its step folders, so a run is resumable, idempotent
and safe to start from a nightly timer.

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

## Quick start

```bash
nightlab run --input ~/photos/trip --output ~/photos/trip-out
```

Photos are symlinked into `trip-out/.nightlab/01_import`, developed, and the finished JPEGs
land in `trip-out/`. Run the same command again (without `--input`) at any time: only new
work is done.

```
nightlab run   --output OUT [--input IN] [--config FILE] [--dry-run] [--no-hints]
               [--no-progress] [-v]
nightlab compare --job OUT -o DIR [--side 800]
nightlab review --job OUT [--port 8765]
nightlab clean --output OUT [--yes]
nightlab tools                                   # installed tools, including plugins
nightlab models list
nightlab models download [NAME ...] [--config FILE] [--all]
```

While the run works, one line on the console says how far it is: the step, the number of
the photos of that step, the time since the start and the estimate of the time to the end.

```
develop 12/47  04:31  eta 12:10
```

The line is erased before a warning is written and drawn again afterwards. When the output
is not a terminal (a log file, a pipe) the line is written now and then instead, so that
the log of the run shows how far it got. A run that is resumed starts at the photos that
are left. `--no-progress` switches the line off.

A run prints a summary table, the photos rejected in this run and any hints:

```
step     tool         done  new  rejected  waiting  errors
import   link           12    -         0        -       0
cull     blur,series    10   10         2        -       0
...
rejected this run (2):
  DSC00031  cull/blur    blurry (sharpness 46 < 50)
  DSC00038  cull/series  series: alternative to DSC00037
```

Exit codes: `0` success (photos waiting at a gate are fine), `1` error (bad config, missing
input, or at least one photo failed), `2` usage error, `130` / `143` interrupted (Ctrl+C,
SIGTERM). An interrupted run cleans up and writes a partial report.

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
| `eyes` | cull | rejects photos whose main face has both eyes closed (not when the person laughs or in a group) | `ai`, 3 models |
| `duplicates` | cull | near-identical frames regardless of time: keeps the best | - |
| `series` (default) | cull | keeps the best shot of a moment (frames seconds apart or one camera burst) | exiftool (optional) |
| `aesthetic` | cull | aesthetic score 1-10 for ranking; rejects only if asked | `ai`, 1 model |
| `basic` (default) | develop | RAW to 16-bit TIFF: lens correction, white balance, auto exposure, filmic curve, denoise (built-in or AI) | `lensfunpy`; `ai` + 1 model for AI denoise |
| `darktable` | develop | RAW to 16-bit TIFF with `darktable-cli`, optionally a style or the RAW's sidecar | `darktable-cli` |
| `nafnet` | develop | RGB denoise (for JPEGs or as an extra pass) | `ai`, 1 model |
| `adjust` | develop, local, style, retouch | fixed global adjustments (exposure, white balance, contrast, tones, saturation) | - |
| `clahe` (default) | local, style | local contrast on lightness | - |
| `face_light` | local | lifts dark faces gently | 1 model |
| `sky` | local | darkens the sky and adds contrast there only | `ai`, 1 model |
| `lut` | style | 3D LUT from a `.cube` file | - |
| `level` | crop | straightens a tilted horizon and crops the borders | - |
| `vlm_judge` | cull | the model scores quality and rejects closed eyes (not when the person laughs or in a group) | `llama-server`, 2 models |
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

- `blur` can still reject photos with little fine detail (fog, a small subject on a plain
  background). The score is the sharpness of the sharpest part of the picture; set a lower
  `threshold`, or restore them (see below).
- `duplicates` ranks by sharpness of the preview, so a recompressed, smaller copy can win over
  the original.
- `vlm_edit` (Qwen3-VL-8B) tends to cool photos; the white balance is measured outside the
  model and may only be moved towards neutral, and `max_temperature` limits it.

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

## Comparison

`nightlab compare` writes a before/after comparison of a job into a folder you choose:

```bash
nightlab compare --job OUT -o ~/photos/comparison
```

The folder holds an `index.html` and a small JPEG of every photo (the original, the result
and the two of them side by side). The page shows, per photo:

- the original (from `01_import`) and the result (the delivered file, or the file the photo
  was rejected with);
- what the tools applied, read from `report.json` (the exposure gain, the lens correction and
  its profile, the parameters of the model, the skin guard and its measurements);
- the scores, the hints and the metadata (camera, lens, exposure settings) of the original;
- the photos that were rejected, with the reason.

The page is a static file: no network, no scripts, nothing is uploaded. `--side` sets the
long side of one half of the comparison picture (800 by default).

## Review: the owner decides

`nightlab review` shows the photos of a job in the browser and lets you decide which ones
stay:

```bash
nightlab review --job OUT [--port 8765]
```

The page shows every photo of the job that is not delivered yet: a small picture of it, what
the judges said about it (the reason, the scores) and three buttons - **keep**, **reject**
and **undo**. Every click is written into `OUT/.nightlab/selection.json` at once, so the
choice is safe even when the server is stopped right away. The next run of nightlab follows
the decisions:

- **keep**: the photo goes on through the workflow. A photo that a judge had rejected is
  restored (the rejection is taken back and the photo is put into the folder of the
  selection step, so that it is not judged again), a photo that is still waiting is not
  judged again either.
- **reject**: the photo is rejected like a judge would do it, with the reason "the owner
  rejected it in the review" in the report.
- **undo**: the decision is forgotten; nightlab decides about the photo again.

The server listens on `127.0.0.1` only and the page is plain HTML without a script: nothing
leaves the machine. The lock of the job is held only while a decision is written, so a run
may work while the page is open.

This is the one place in the workflow where you decide; every other step is automatic.

## Manual gates

- `cull = "manual"`: browse `01_import` and copy, move or symlink the photos you want to keep
  into `02_cull` (the JPEG of a RAW+JPEG pair is enough).
- Any later step set to `"manual"`: the waiting photos are turned into real files in the
  previous step folder (never links to originals). Edit them in any program and save the
  result into the gate folder with the same file name stem.

Each gate folder contains `_NIGHTLAB_README.txt` with the number of waiting photos. Run
`nightlab run --output OUT` again after placing files.

A photo is identified by its file name stem: `DSC00034.ARW` and `DSC00034.JPG` are one photo,
and the RAW is preferred over a TIFF or JPEG. A photo with a file in the output folder is
done; otherwise it continues after the highest step folder that holds it.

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
# ubatch = 64                  # physical batch size of the server; a smaller value makes a
#                              # GPU that hangs easier to survive (the default of llama-server
#                              # is used when the line is not there)
# endpoint = "http://127.0.0.1:8080"   # an already running server (loopback only)
# api_key_env = "MY_VLM_KEY"            # environment variable with its API key
```

- **Answers** are JSON constrained by a schema and checked again (types, ranges), at
  temperature 0 with a fixed seed. An invalid or late answer is asked again up to two times,
  then the tool falls back to its non-model behaviour. Every retry and fallback is shown: in
  the `vlm problems` list on the console, the `vlm` column of the summary and
  `last_run.vlm` in the report. `last_run.applied` lists the parameters actually applied,
  with the model's reasons.
- **Language:** every prompt asks for English. A model that slips into another language (a
  Chinese word in a rationale) is cleaned up: the characters that are not English are
  removed and the change is shown as a `foreign_text` problem in the report.
- **Cache:** valid answers are stored in `OUT/.nightlab/vlm-cache/`, so a re-run never asks
  again. Prompts are versioned and the version is part of the cache key: `vlm_judge` (3),
  `vlm_series` (3), `vlm_edit` (5), `vlm_local` (4), `vlm_crop` (3).
- **Skin guard:** `vlm_edit`, `vlm_local` (and `adjust` with `skin_guard = true`) measure the
  skin colour of every face before and after the edit and scale the colour edits back if
  skin would turn orange or leave the natural range. It needs the `yunet` model.
- **A GPU that hangs:** when a question does not come back within `timeout` seconds, the
  server is started again and the question is asked once more (up to two times). The
  `ubatch` setting makes the batch that the GPU gets smaller, which helps when the driver
  hangs on a big batch; a build of llama-server that does not know the option is asked
  about it first, so an old build is never started with an argument it refuses.
- **Time** with an 8 GB GPU and an 8-core CPU: about 10 s to start the model, 5-15 s per
  question, one to two minutes of AI raw denoise per 24 MP RAW. Expect one to three minutes
  per RAW photo, a few hundred photos in a night.

Details of each tool, the skin guard and the server handling:
[docs/tools.md](docs/tools.md#local-vision-language-model).

## Skin tones

Faces are found (`yunet`) and the colour of the skin is measured in OkLCh (a hue angle and a
chroma). An edit that would push the skin towards orange is scaled back, and skin that is
still outside the natural range after the edit is pulled back into it gently: the hue is
rotated and the chroma reduced, only on the pixels that look like skin. A black and white
photo keeps none of it - it gets no colour at all.

The correction touches only the pixels whose hue is near the hue of the skin of that face,
so hair and the background keep their colour even when they lie inside the face box.

Without the `yunet` model no face is found and the guard does nothing; then every photo
gets a hint that says so, and the log says it once. Download the model with
`nightlab models download`.

The thresholds have sensible defaults and can be changed in the `[skin]` table of the
pipeline file:

```toml
[skin]
hue_min = 20.0            # the lowest hue a natural skin tone may have
hue_max = 80.0            # the highest one
chroma_max = 0.13         # the highest chroma of a natural skin tone
orange_hue = 57.0         # the hue that reads as "orange"
orange_span = 20.0        # how wide the orange zone is (degrees)
orange_penalty = 0.015    # how much chroma is taken away at the heart of it
max_chroma_gain = 0.015   # how much the edit may raise the chroma of the skin
max_orange_shift = 4.0    # how far the edit may pull the hue towards orange (degrees)
correct = true            # false: never pull the skin back, only scale the edit down
max_correct_hue = 12.0    # how far the correction may move the hue (degrees)
max_correct_chroma = 0.03 # how much chroma the correction may take away
monochrome_chroma = 0.005 # below this mean chroma a photo is black and white
```

To see what the guard measured and which thresholds it hit:

```console
$ nightlab skin --job out            # what the guard did in a run (from report.json)
$ nightlab skin photos/family-01.tif # the colour of the faces of a photo
```

```
photo     face  before (hue/chroma)  after (hue/chroma)  natural  thresholds
family-01 1     65.2 / 0.115         58.0 / 0.138        no       chroma 0.138 above the ceiling 0.116
```

## Report and hints

Every run rewrites `OUT/.nightlab/report.json`: `last_run` (times, the step table, errors,
warnings, hints, scores of every evaluated photo, applied parameters, VLM statistics) and
`rejected` (the current set of rejected photos, kept in step with the `_rejected/` folders).
`--dry-run` runs no tools and writes nothing; steps with judges show `?` as rejected.

Tools attach short hints to photos, for example `ISO 6400: strong denoise applied`.
`--no-hints` only stops printing them; to change what is stored:

```toml
[hints]
enabled = true                 # false: hints are neither stored nor printed
steps = ["cull", "local"]      # optional: only hints of these steps
```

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
anything in `01_import` or `02_cull`, symlinks or originals. A disk that runs out of space
stops the run with a partial report; run again after freeing space.

To get an earlier result back, put a file with the same stem into the step folder you want
to continue from. To redo a photo, delete its file in the output folder (and any file of it
you placed in a step folder) and run again.

## Clean

`nightlab clean --output OUT` empties the step folders and the model answer cache; it keeps
`pipeline.toml`, `report.json`, `run.log` and the delivered photos. It asks for confirmation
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
denoise adds one to two minutes per photo on the CPU; the other model tools a few seconds.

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
uv run pytest                 # unit tests, no real photos needed
uv run ruff check . && uv run ruff format --check . && uv run mypy src
NIGHTLAB_TEST_RAW_DIR=/path/to/raws uv run pytest tests/integration   # optional
```

CC0 sample RAW files for the integration test: <https://raw.pixls.us/>. Changes:
[CHANGELOG.md](CHANGELOG.md).

### The acceptance test on the test set

The whole default pipeline can be checked against the test set of the workstation:

```bash
NIGHTLAB_TEST_SET=~/nightlab-testset uv run pytest tests/integration/test_acceptance.py
```

`expect.toml` next to the photos says what nightlab should do with every photo. It stays
with the photos, so that no name of a photo ends up in the repository:

```toml
[[cases]]
photo = "family-01"
expect = "keep"          # or "reject", or "any" (not checked)

[[cases]]
photo = "blurry-01"
expect = "reject"
reason = "blur"          # a part of the reason (optional)
```

The test runs the pipeline on the photos (they are only read), checks every expectation and
prints what happened with every photo. A second file name (`NIGHTLAB_TEST_EXPECT`) can
point at the expectations when they are not next to the photos, a third one
(`NIGHTLAB_TEST_CONFIG`) names a pipeline file to use instead of the built-in one.

The tests with the real models (`tests/integration/test_real_models.py`) run when the face
models are downloaded (`nightlab models download yunet face-landmarks face-blendshapes`).

## Licence

MIT, see [LICENSE](LICENSE).

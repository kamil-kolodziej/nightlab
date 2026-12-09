# nightlab

`nightlab` runs a folder of photos through a fixed, configurable post-processing
workflow and delivers finished JPEGs into a flat output folder. Every step can be
switched off, handed to a human (a *manual gate*) or run by one or more automatic
tools. The state of a job is nothing more than the files in its step folders, so a
run is resumable and idempotent and safe to start from a nightly timer.

- Out of the box: `nightlab run --input photos --output out` turns camera RAW files
  into improved JPEGs. The default pipeline needs only Python packages: no models and no
  external programs (see [Dependencies & licences](#dependencies--licences)).
- Automatic culling: blurry or badly exposed photos, closed eyes, duplicates and weaker
  shots of a burst are set aside, not deleted, and can be restored
  (see [Rejection](#rejection)).
- Optional AI tools run locally on the CPU: face-aware sharpness, eye state, sky
  adjustments, face lighting and aesthetic scores (see [Models](#models)).
- Optional heavy path: a local vision-language model judges the photos and suggests the
  corrections, with AI raw denoise and precise masks (see
  [Local vision-language model](#local-vision-language-model)). The default stays light and
  works without a GPU.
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

The defaults of the built-in pipeline are marked (default); everything else is opt-in.
The columns on the right say what a tool needs beyond the base install (details in
[Dependencies & licences](#dependencies--licences)).

| Tool | Step(s) | Behaviour | Needs |
|---|---|---|---|
| `link`, `copy` | import | symlink / copy supported files from the input folder; `rename = "date"` prefixes the names with the capture time | - |
| `blur` (default) | cull | judge: rejects photos that are blurry everywhere; looks at the largest face if the `yunet` model is available | `yunet` (optional) |
| `exposure` | cull | judge: rejects extreme over- or underexposure, hints at moderate clipping | - |
| `eyes` | cull | judge: rejects photos whose main face has both eyes closed | extra `ai`, 3 models |
| `duplicates` | cull | group judge: near-identical frames regardless of time, keeps the best | - |
| `series` (default) | cull | group judge: keeps the best shot(s) of a moment (frames seconds apart, or a camera burst) and rejects the alternatives | exiftool (optional) |
| `aesthetic` | cull | judge: reports an aesthetic score (never rejects unless asked) | extra `ai`, 1 model |
| `basic` (default) | develop | RAW to 16-bit TIFF: lens correction, camera white balance, auto exposure (`target_key`), filmic curve, sRGB, denoise (`denoise`: built-in `nlm` by ISO, AI `nind` or `okeinla` on the raw data, or `none`) | `lensfunpy`; extra `ai` + 1 model for the AI denoise |
| `darktable` | develop | RAW to 16-bit TIFF with `darktable-cli` (optionally a style and the RAW's sidecar) | `darktable-cli` |
| `clahe` (default) | local, style | CLAHE on lightness, blended by `amount` (0-1) | - |
| `face_light` | local | lifts dark faces gently with a soft mask | 1 model |
| `sky` | local | darkens the sky and adds contrast there only | extra `ai`, 1 model |
| `lut` | style | applies a 3D LUT from a `.cube` file | - |
| `level` | crop | straightens a tilted horizon and crops the borders | - |
| `adjust` | develop, local, style, retouch | deterministic global adjustments: `exposure_ev`, `temperature`, `tint`, `contrast`, `highlights`, `shadows`, `whites`, `blacks`, `saturation`, `vibrance` (all 0 by default) | - |
| `nafnet` | develop | RGB denoise with NAFNet (tiled), for JPEGs or as an extra pass | extra `ai`, 1 model |
| `vlm_judge` | cull | judge: the vision-language model scores technical and aesthetic quality and rejects closed eyes | `llama-server`, 2 models |
| `vlm_series` | cull | group judge: the model picks the best shot of every moment and keeps genuinely different scenes | `llama-server`, 2 models |
| `vlm_edit` | develop | the model suggests global corrections (the `adjust` parameters) in a short loop; a skin guard keeps skin natural | `llama-server`, 3 models |
| `vlm_local` | local | the model proposes region edits (sky, subject, faces, background); masks by SAM 2.1 or soft boxes; skin guard | `llama-server`, 3 models, extra `ai` + 1 model for SAM |
| `vlm_crop` | crop | the model proposes a crop and confirms or vetoes the level correction | `llama-server`, 2 models |
| `jpeg` (default) | export | optional resize (`max_side`), unsharp mask (`sharpen`), JPEG at `quality`, EXIF copied from the source files (including GPS unless `gps = "strip"`) | exiftool (optional) |
| `webp`, `avif` | export | the same options as `jpeg`, written as WebP / AVIF | exiftool (optional) |
| `copy` (default) | deliver | copy the finished file into the output folder (never overwrites) | - |

Tools that evaluate photos instead of changing them are called *judges*; `nightlab tools`
shows each tool's type (`tool`, `judge` or `import`). A step may list judges and
processing tools together, for example `cull = ["blur", "series"]`. The tools of a step run
one after the other across all photos of the run, so a judge sees the results of the
tools before it. Put `eyes` (or `aesthetic`) before `series` or `duplicates`: their scores
are then used to pick the best shot.

Options live in `[options.<tool>]` and are keyed by tool name only, so a tool used in two
steps (for example `clahe` in `local` and `style`) shares one option table. This also means
that `import = "copy"` and `deliver = "copy"` share `[options.copy]`; each tool reads only the
keys it knows (here `rename` belongs to the import), and a key that no tool of that name
accepts is a configuration error.

`nightlab tools` lists everything installed, including plugins.

An example pipeline using most tools:

```toml
[steps]
import  = "link"
cull    = ["blur", "exposure", "eyes", "duplicates", "series"]
develop = "basic"
local   = ["face_light", "sky", "clahe"]
style   = "none"
crop    = "level"
export  = "jpeg"
deliver = "copy"

[options.link]
rename = "date"

[options.jpeg]
max_side = 3000
metadata = "exiftool"
```

#### `import`: `link` and `copy`

`rename = "none" | "date"` (default `"none"`). With `"date"` every file name is prefixed
with the capture time, `YYYYMMDD-HHMMSS-<original name>`, read from the EXIF
`DateTimeOriginal`; both files of a RAW+JPEG pair get the same prefix, taken from the RAW if
there is one. A photo without a capture time keeps its name (a warning is logged). If two
files would end up with the same name, the job is not created.

#### `blur`

Scores `sharpness` (the 90th percentile of the Laplacian variance over an 8x8 grid of tiles
of a preview with a long side of 1500 px, taken from the first source that is at least that
large (camera JPEG, working file, embedded RAW thumbnail, half-size RAW decode), so a sharp subject in front of a soft background
counts as sharp) and rejects photos below a threshold. Options:

- `strictness = "low" | "medium" | "high"` (default `"low"`: only obvious cases) sets the
  threshold to 50, 80 or 120;
- `threshold = <number>` overrides the strictness;
- `use_faces = "auto" | "yes" | "no"` (default `"auto"`): when a face is found, a photo is
  also kept if the largest face is sharp (`face_sharpness`, the Laplacian variance of the
  face reduced to 256 px; faces narrower than 48 px of the preview are ignored). `"auto"`
  does this only if the `yunet` model is already downloaded, `"yes"` requires it (and
  downloads it before the run), `"no"` never looks for faces.
  The report gets a `faces` score (the number of faces found) whenever detection ran; in
  `"auto"` mode without the model a single hint tells you how to download it;
- `face_threshold = <number>`: the limit for `face_sharpness`; the default follows the
  strictness (25, 40 or 60).

#### `exposure`

Reports `clipped_highlights` (percent of pixels at least 250 of 255 in luma),
`clipped_shadows` (at most 5) and `mean_luma`. It rejects only extremes. The limits per
`strictness` (`"low"` default, `"medium"`, `"high"`) are: highlights above 40 / 25 / 15 %,
shadows above 90 / 75 / 60 %, mean luma below 8 / 15 / 25 or above 247 / 240 / 230.
`max_highlights`, `max_shadows`, `min_luma` and `max_luma` override single limits.
Moderate clipping (highlights above 5 %, shadows above 15 %) only adds a hint such as
"8 % highlights clipped".

#### `eyes`

Detects faces (YuNet), reads the eye blink scores of up to `max_faces` faces (default 5;
faces narrower than 40 px are skipped) with the MediaPipe face landmark and blendshape models
(converted to ONNX, run by onnxruntime; the `mediapipe` package is not used) and reports
`eyes_open` = 1 minus the larger blink score of the largest face. The photo is rejected only
if both eyes of the largest face are closed (only the largest face decides; if it has no
usable landmarks the photo is kept with a hint) (blink at least `blink_threshold`, default 0.6;
`strictness = "medium"` or `"high"` lower it to 0.5 or 0.4). Closed eyes of a smaller face only
add a hint. Photos without a face are kept and get no score.

#### `duplicates`

Frames whose perceptual hash is within `hash_distance` (default 4) of the first frame of a
group (names in alphabetical order), whatever their capture times, form a group. The best
frame by `rank_by` (default `["eyes_open", "sharpness"]`, like `series`) stays; the others
are rejected as `duplicate of <best photo>`. It reports `duplicate_group` and `duplicate_size`.

#### `series`

Photos form one **moment** if each is at most `moment_seconds` (default 3.0, from the EXIF
capture time with sub-seconds; an invalid offset counts as no offset) after the one before,
or if the camera recorded them as one burst. A moment lasts at most `max_span_seconds`
(default 10) after its first photo, unless all its photos are one camera burst, so a slowly
changing scene does not chain into one endless series. How the frames look is *not* compared
with the first frame: a subject that moves (a sledge going down a slope, a running child)
changes a lot over a moment. Only a photo that is clearly a different scene than the one
before it (perceptual-hash distance above `split_hash_distance`, default 28 of 64) starts a
new moment. A photo whose hash cannot be computed is not split off (the hash only ever
splits). Photos without a (readable) capture time are never grouped. In each moment the best `keep`
photos (default 1) stay; the others are rejected with the reason
`series: alternative to <best photo>`. The ranking is lexicographic over `rank_by`
(default `["eyes_open", "sharpness"]`) using the scores of earlier tools; a score missing
for any photo of the moment is not used, and if nothing is left `series` measures the
sharpness itself. It reports `series_id` and `series_size` for photos in a series.

If `exiftool` is installed, burst information of the camera is used as well
(`use_exiftool = "auto"`, the default; `"no"` never runs it): shots with the same burst
identifier, or consecutive sequence numbers in a continuous drive mode, stay in one moment
even if they are further apart than `moment_seconds`. Without exiftool only the capture times
count. (Earlier versions called these options `gap_seconds` and `hash_distance` and compared
every frame with the first one of the series; the old names are an error that names the new
one.)

#### `aesthetic`

Reports `aesthetic`, the mean of the 1-10 score distribution of the NIMA (MobileNet)
model, for ranking. It never rejects unless `reject_below` is set (a number from 1 to 10).

#### `basic` and `darktable`

`basic` corrects the lens (`lens_correction = true`, the default): distortion, lateral
chromatic aberration and vignetting from the [lensfun](https://lensfun.github.io/) database,
looked up by the EXIF camera and lens name and applied in linear light before tone mapping.
A lens that is not in the database leaves the photo as it is and adds the hint
`lens not in lensfun database: <name>`. `lens_correction = false` switches it off.

`vignetting` (a number from 0 to 1, default `0.5`) sets the strength of the vignetting
correction: each pixel is multiplied by `1 + vignetting * (gain - 1)`, where `gain` is the
full lensfun correction. `0` leaves the vignetting alone and `1` applies the full
correction. The default is a deliberately partial correction that keeps some natural
vignetting, so the corners are not lifted to the brightness of the centre. Distortion and
chromatic aberration are always corrected fully.

`darktable` runs `darktable-cli` and needs darktable installed. The RAW is hard-linked (or
copied) into a private temporary folder, together with darktable's configuration, cache and
an in-memory library, and sidecar writing is turned off: your originals and your darktable
library are never touched. Options:

- `style = "<name>"`: a darktable style; it needs `use_user_config = true`, because styles
  live in your `~/.config/darktable`;
- `use_user_config = true|false` (default `false`): make your styles available. `darktablerc`,
  `data.db` and `styles/` of your darktable configuration folder (`$XDG_CONFIG_HOME/darktable`
  or `~/.config/darktable`) are copied into the private temporary folder, and `darktable-cli`
  runs on the copy only, so your own files are never changed. The library is not used;
- `xmp = "auto" | "none"` (default `"auto"`): apply the darktable sidecar
  (`<name>.ARW.xmp` or `<name>.xmp`) found next to the original RAW;
- `timeout = <seconds>` (default 300).

`denoise` chooses how `basic` removes noise:

- `"nlm"` (default): the built-in non-local-means denoise, strength by ISO;
- `"nind"` or `"okeinla"`: an AI raw denoiser (RawNIND UtNet2, or Okeinla, a NAFNet that
  denoises and demosaics) that works on the CFA of Bayer sensors before demosaicing, on the
  CPU in 512 px tiles. It needs the extra `ai` and the model (`nightlab models download`).
  `nind` also handles sensors without a Bayer filter (X-Trans, ...) after demosaicing;
  `okeinla` is for Bayer sensors only and falls back to `nlm` (with a hint) for others;
- `"none"`: no denoise.

The models smooth what they take for noise, which on a noisy photo includes fine detail. The
denoised image is therefore combined with the original where it shows structure: edges and
textures regain their original detail, flat areas stay denoised. Sites that were clipped in
the raw data keep their original value, so highlight handling still sees the clipping. A tile
that is nearly black, or whose model output has no usable scale, is left undenoised instead of
being scaled wildly, and a model that returns non-finite values falls back to `nlm` with a hint.

`denoise_strength` blends the AI result with the untouched raw data (0 to 1). Without it the
strength depends on the ISO (1.0 up to ISO 3200, then 0.9, 0.8 and 0.7 for the highest
ISOs), because the models can smooth too much at very high ISO. Give a number, or a table
of ISO limits: `denoise_strength = { "1600" = 1.0, "6400" = 0.7 }`. Expect about one to two
minutes per 24 MP photo on an 8-core CPU for the AI denoise. The AI denoisers (and `nafnet`) hold
about 40 bytes per pixel at peak (roughly 1 GB for 24 MP, 2.5 GB for 60 MP); images above 60 MP are not
given to them: `basic` falls back to `nlm` with a hint, `nafnet` fails the photo with a clear message.

#### `adjust` and `nafnet`

`adjust` applies the same fixed adjustments to every photo (tiff or jpeg in, the same kind
out; 16 bit and the ICC profile are kept). Exposure and white balance are gains in linear
light; highlights, shadows, whites and blacks are smooth luminance-masked gains that keep the
hue; contrast is an S-curve around mid grey; saturation and vibrance scale the chroma in
OkLCh. Pixels that would leave the gamut are scaled back along their colour, so a strong warm
`temperature` can lower the luminance of bright highlights a little. All values are
0 (no change) unless set: `exposure_ev` from -2 to 2, every other control from -1 to 1. It is
the light alternative to `vlm_edit` and its building block. `skin_guard = true` (default
`false` here) turns on the [skin guard](#skin-tones) for the fixed values.

`nafnet` denoises an RGB image with NAFNet (SIDD weights) in 768 px tiles. It follows
darktable's contract: sRGB input, and for images with large near-black areas a square-root
boost in linear light that is undone afterwards. `strength` (0 to 1, default 1) blends with
the original. Use it for JPEG-only photos or as an extra pass.

#### `face_light` and `sky`

Both tools assume sRGB-encoded data; an embedded ICC profile is passed through unchanged.

`face_light` finds faces (YuNet) and lifts each one inside a soft elliptical mask, in linear
light, by at most `amount` EV (default 0.3), only if the face is darker than the median of
the image by more than `min_gap` EV (default 0.5). Highlights are never pushed into clipping.
Without a face, or without a dark one, the file is passed on unchanged. With
`faces = "sam"` (instead of the default `"yunet"`) the mask of each face comes from SAM 2.1
prompted with the face box, falling back to the ellipse (with a hint) if the mask looks wrong.

`sky` segments the sky at 512 px (SegFormer-B0, ADE20K), sharpens the mask along the edges
of the image (guided filter) to avoid halos, and inside the sky darkens by `darken` EV
(default 0.3), adds local contrast (`contrast`, default 0.3, CLAHE) and a little colour
(`saturation`, default 0.1). With less than `min_fraction` (default 0.05) sky the file is
unchanged and the hint `no sky detected` is added. With `mask = "sam"` (instead of the
default `"segformer"`) SAM 2.1, prompted with the box of the segmented sky, gives a more
precise mask; if it does not agree with the segmentation the segmentation is used (with a
hint).

#### `lut` and `level`

`lut` applies a 3D LUT from a `.cube` file (`file`, required; `~` is expanded) with trilinear
interpolation, blended by `strength` (0-1, default 1). `file` must be an absolute path
(or start with `~`), because a relative path would depend on where nightlab is started. The
LUT is applied to the sRGB-encoded image, as most creative LUTs expect. 1D LUTs and
unknown keywords in the file are not supported. A missing or invalid file is a configuration
error. The file is read line by line and limited to 16 MiB. Expect about 10 s per 24 MP photo
(numpy, in strips).

`level` detects the dominant near-horizontal line (Canny and a probabilistic Hough transform
on a reduced copy), within `max_angle` degrees (default 5) of horizontal. If the lines agree
well enough (`min_confidence`, default 0.5, relative to the image width) it rotates by the
median angle and crops to the largest rectangle of the original aspect ratio that has no
empty borders. The agreeing lines must form one dominant line: parallel stripes (floorboards,
fences) are not mistaken for a horizon. Otherwise the file is unchanged with the hint
`horizon not detected`.

#### `jpeg`, `webp`, `avif`

Options: `quality` (JPEG 92, WebP 90, AVIF 75), `sharpen` (0-2, default 0.3), `gps`
(`"keep"` or `"strip"`), `max_side` (reduce the long side to at most this many pixels, never
enlarges) and `metadata = "basic" | "exiftool"` (default `"basic"`). `"exiftool"` copies all
metadata from the RAW (or else the camera JPEG) with exiftool, sets Orientation to 1 and
removes embedded previews; it needs `exiftool` on the `PATH`, version 12.38 or newer (older ones have a code-execution
flaw, CVE-2022-23935; nightlab checks `exiftool -ver` before the run). WebP and AVIF files are an
output format: they are delivered like JPEGs but never imported from an input folder.
WebP is limited to 16383 pixels per side; a larger image is reduced to that, with a hint. AVIF
needs a Pillow build with AVIF support (the usual wheels have it).

### Local vision-language model

The tools `vlm_judge`, `vlm_series`, `vlm_edit`, `vlm_local` and `vlm_crop` ask a
vision-language model (VLM) that runs on your machine: the model judges and decides, the
deterministic tools change the pixels. The model never generates or paints pixels. The light
tools remain: every model-driven tool has a CPU alternative (`blur`/`exposure`/`eyes` for
`vlm_judge`, `series` for `vlm_series`, `basic` and `adjust` for `vlm_edit`, `face_light`,
`sky` and `clahe` for `vlm_local`, `level` for `vlm_crop`), and the built-in default pipeline
uses only those. [`examples/pipeline-vlm.toml`](https://github.com/kamil-kolodziej/nightlab/blob/main/examples/pipeline-vlm.toml)
shows the heavy path. It lives in the source repository and is not part of the installed
package: download the file or use a checkout.

**Setup**

1. Install llama.cpp's `llama-server` (a build with the Vulkan or CUDA backend for GPU use;
   for example the `llama.cpp` package of your distribution) and the extra:
   `uv sync --extra ai`.
2. Download the models once, while online:
   `nightlab models download --config pipeline-vlm.toml` (Qwen3-VL-8B Q4_K_M and its
   projector, about 6.2 GB; SAM 2.1, about 0.2 GB; the raw denoiser, about 0.1 GB).
3. `nightlab run --input photos --output out --config pipeline-vlm.toml`.

nightlab starts one `llama-server` per run on `127.0.0.1` and a free port, only when a
question has to be asked (answers found in the cache need no server), waits for it to be
ready, uses it for all photos and stops it at the end, also on errors and interrupts.
`[vlm]` configures it:

```toml
[vlm]
model = "qwen3-vl-8b-q4km"     # catalogue name (the model and its projector)
gpu_layers = 99                # layers on the GPU; 0 = CPU only
context = 8192
threads = 8
timeout = 300                  # seconds per request
preview_side = 1280            # long side of the images sent to the model
# endpoint = "http://127.0.0.1:8080"   # use a server that is already running
# api_key_env = "MY_VLM_KEY"            # environment variable with that server's API key
```

An `endpoint` must be a loopback address (`127.0.0.1`, `::1`, `localhost`); anything else is a
configuration error, and nightlab then neither starts nor stops a server. A server that cannot
be started or reached stops the run with a clear message.

**Privacy.** Photos are sent only to that local server, as small JPEG previews of the step's
working file. The server binds to the loopback interface; no photo, preview or answer leaves
the machine, and models are downloaded before a run, never during one.

**Answers.** The model answers in JSON that is constrained by a schema and checked again by
nightlab (types, ranges). Requests use temperature 0 and a fixed seed. An answer that is
invalid, out of range, truncated or late is asked again up to two times, then the tool falls
back to its non-model behaviour (keeps the photo, ranks by scores, leaves the image alone, ...).
**Every retry and every fallback is shown**: the console always prints a list `vlm problems`
(it is not hidden by `--no-hints`), the summary table gets a `vlm` column with the number of
fallbacks per step, and `report.json` lists them in `last_run.vlm.problems` (photo, tool, step,
attempt, kind - `invalid_json`, `out_of_range`, `timeout`, `server_error`, `clamped`,
`bad_mask` -, detail and what was done). `last_run.vlm` also has the model, the server's start
and stop times, the number of requests and the cache hits, and `last_run.applied` lists, per
photo, step and tool, the parameters that were actually applied (adjustments, regions,
crop, denoise) with the model's reasons, so a result can be explained.

**Server security.** Each run gives its `llama-server` a random API key through the environment
(`LLAMA_API_KEY`, never the command line) and sends it with every request; a server on the port that
answers without it is refused as foreign. For an external `endpoint` set `api_key_env` to the name of
an environment variable that holds its key. The server's log (`OUT/.nightlab/vlm-server.log`, the
previous one is kept as `.log.1`) and pidfile are created without following symlinks (mode 0600);
cache entries, notes and the pidfile are read without following symlinks and without blocking on
special files, and at most 1 MiB. A stale server found through the pidfile is only signalled if its
pid, start time and command name match, and its process group only if it leads one that is not
nightlab's own. Model notes shown to later prompts are reduced to one line of plain text.
`nightlab clean` also removes the pidfile and the logs.

**Server problems.** nightlab checks before every request that the server process is alive; a
dead server, or a server that does not answer three questions in a row, stops the run with the
tail of the server's log (`OUT/.nightlab/vlm-server.log`, trimmed to a few MB). A request that
times out restarts the server, so a generation that never ends cannot block it. A server that
nightlab started must report the expected model before it is used. The server also dies with
nightlab if nightlab is killed (`SIGKILL`, out-of-memory): on Linux the kernel is asked to
terminate it (`PR_SET_PDEATHSIG`), and a pidfile (`OUT/.nightlab/vlm-server.pid`, pid plus start
time) lets the next run stop a leftover `llama-server` before it starts. With `gpu_layers = 0`
the projector also stays on the CPU (`--no-mmproj-offload`).

**Cache.** Valid answers are cached in `OUT/.nightlab/vlm-cache/`, keyed by the preview's
content, the prompt id and version, the model and the schema, so a re-run never asks again.
`nightlab clean` removes the cache.

**Prompts** are English package resources (`src/nightlab/vlm/prompt_files/`), each with a
version that is part of the cache key: `vlm_judge` (1), `vlm_series` (2), `vlm_edit` (2),
`vlm_local` (2), `vlm_crop` (2). Changes in version 2: `vlm_local` asks for boxes on the model's
own 0-1000 grid and never warms people; `vlm_edit` asks for natural skin tones and does not warm
scenes lit by warm lamps; `vlm_series` asks for `same_scene` and `also_keep`. (Raising a version
makes the cache ask again.)

**The tools**

- `vlm_judge` (cull): scores `vlm_technical` and `vlm_aesthetic` (1-10) and `vlm_eyes_closed`
  (0-1, confidence times closed). By default it rejects only a photo whose main face has closed
  eyes with confidence of at least 0.8 (`reject_eyes = true`, `eyes_confidence = 0.8`); rejecting
  by a low technical score is off unless `reject_technical_below` (1-10) is set. Reasons start
  with `vlm:`. Put it before `vlm_series`, or use `rank_by = ["vlm_aesthetic"]` with `series`.
- `vlm_series` (cull): the options of `series` (the same moments) plus `group_size` (default
  4). Moments with more photos than `keep` are decided by the model; larger ones as a tournament
  of groups of `group_size`. For every group the model gives the `best` photo, `same_scene`
  (are all of them one scene?) and, if not, `also_keep`: the photos that show a genuinely
  different scene. Those are kept as well; the others are rejected with
  `vlm series: alternative to X - <reason>`. If the model says the scenes differ but names no
  photo, the whole group is kept. The shots found to be other scenes are then sorted among
  themselves in the same way (the same `keep`, up to two levels), so two shots of one other
  scene that happened to be in different groups are not both kept. If the model fails, the
  moment is ranked by scores like `series` does.
- `vlm_edit` (develop, after `basic`): up to `iterations` (default 2) rounds; each round the
  model sees the photo with the corrections so far (and the ISO, shutter time, aperture and focal
  length, and the scene description from `vlm_judge`) and suggests more `adjust` parameters,
  or says it is done. The prompt asks for natural, neutral skin and says not to warm scenes
  that are already lit by warm artificial light. The sums over the rounds are limited by
  `max_exposure` (1.0 EV), `max_temperature` (0.15), `max_tint` (0.15) and `max_other` (0.6)
  and applied once to the original, after the [skin guard](#skin-tones) (`skin_guard = true`).
  `max_temperature = 0` or `max_tint = 0` means "never touch".
- `vlm_local` (local): up to `max_regions` (default 3) edits of `sky`, `main_subject`, `faces`
  or `background` with `exposure_ev`, `contrast`, `saturation` and `temperature`, clamped by
  `max_exposure` (0.7) and `max_other` (0.4). The model gives each box as integers on its own
  0-1000 grid (boxes already given as 0-1 fractions are accepted, with a hint); a box that
  lies outside the picture is not turned into a SAM prompt. The temperature of `faces` and
  `main_subject` is never changed (clamped to 0 and recorded), and the [skin
  guard](#skin-tones) (`skin_guard = true`) checks the result. Masks come from SAM 2.1 prompted with the box
  (`mask = "sam"`), refined at the edges with a guided filter, or soft boxes (`mask = "box"`,
  no SAM model); an unusable SAM mask falls back to the box and is reported.
- `vlm_crop` (crop, off by default): proposes a crop (at most `max_crop` = 15 % per side, keeping
  the aspect ratio unless `free_aspect = true`) and confirms or vetoes the level correction that
  `level` would apply (the answer `none` while a tilt was found counts as a veto, that is no
  rotation). If the model fails only the level correction is applied.

**Expected times** on an 8-core CPU with an 8 GB GPU: model start about 10 s per run, each
question about 5-15 s (the first image of a run is slower), the AI raw denoise one to two minutes
per 24 MP photo, SAM a few seconds per image: plan for a few minutes per photo, for a dozen
photos every few days.

### Skin tones

White balance changes on a whole photo easily turn skin orange, so `vlm_edit` and `vlm_local`
(and, if asked, `adjust`) are held back by a **skin guard** that needs no further question to
the model. After the edit has been decided, faces are detected (YuNet, on a copy reduced to
1024 px) and the skin colour in the middle of every face is measured before and after the edit
(the median of the OkLab a and b of skin-like pixels, as a hue angle and chroma in OkLCh).
Only the colour edits are judged: the result is compared with a baseline that has the same
exposure, contrast and tone edits but no temperature, saturation or vibrance, not with the
original (brightening a dark face changes its chroma, which is not a colour problem). If the
result is not acceptable, temperature, saturation and vibrance of the edit are scaled to
75 %, 50 %, 25 % and finally 0 until it is; a face that can be measured in the baseline but
not after the edit fails that strength. Acceptable means:

- the skin stays inside a natural range: hue 20-80 degrees and chroma up to 0.13 (typical
  skin is at hue 30-76, chroma 0.05-0.115);
- the edit raises the chroma by at most 0.015 and pulls the hue towards orange (57 degrees) by at
  most 4 degrees, unless the skin started above 57 degrees and stays in the natural range
  (correcting a yellow cast, 75 to 60 degrees, is allowed);
- skin that already lay outside the range (lit by warm lamps) may not get worse, and anything
  that moves it away from orange is fine.

Photos without faces are not touched by the guard. The outcome is stored in
`last_run.applied` as `skin_guard` (faces, `before` and `after` as hue and chroma per face,
`baseline`, `scaled_temperature_from` and `to`) and a hint says when an edit was reduced. The face
model `yunet` is a requirement of these tools unless `skin_guard = false`.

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

- `last_run`: start and finish time, `dry_run`, `interrupted` (and `stopped`, the reason, when
  the whole run was stopped because the disk is full), the table of steps
  (including `rejected` per step), errors, warnings, hints and the scores of every
  evaluated photo; `applied` (the parameters that tools applied, per photo, step and tool,
  when a tool reports any) and `vlm` (model, server times, requests, cache hits and every
  retry and fallback, when a model-driven tool ran; see
  [Local vision-language model](#local-vision-language-model));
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

Some tools need a model file (a neural network). Built-in models, all small ONNX files that
run on the CPU:

| Model | Used by | Size | Licence |
|---|---|---|---|
| `yunet` (face detection) | `blur` (optional), `eyes`, `face_light`, the skin guard of `vlm_edit`, `vlm_local` and `adjust` | 0.2 MB | MIT |
| `face-landmarks`, `face-blendshapes` (MediaPipe Face Landmarker, ONNX) | `eyes` | 4.9 + 1.9 MB | Apache-2.0 |
| `segformer-b0-ade` (SegFormer-B0, ADE20K) | `sky` | 15 MB | NVIDIA Source Code License (non-commercial) |
| `nima-mobilenet` (NIMA aesthetic score) | `aesthetic` | 12.9 MB | Apache-2.0 (weights by idealo; unofficial ONNX conversion) |
| `qwen3-vl-8b-q4km` + `qwen3-vl-8b-mmproj-f16` (Qwen3-VL-8B-Instruct, GGUF) | `vlm_*` tools | 5.0 + 1.2 GB | Apache-2.0 |
| `rawdenoise-nind` (RawNIND UtNet2, Bayer and linear) | `basic` with `denoise = "nind"` | 58 MB | GPL-3.0 |
| `rawdenoise-okeinla` (Okeinla, NAFNet for Bayer raw) | `basic` with `denoise = "okeinla"` | 109 MB | GPL-3.0-only (NAFNet part MIT) |
| `denoise-nafnet` (NAFNet, SIDD) | `nafnet` | 108 MB | MIT |
| `sam21-small` (SAM 2.1 Hiera small, ONNX) | `vlm_local`, `sky` and `face_light` with SAM | 170 MB | Apache-2.0 (weights; the SA-1B training data is research-only) |

The model files are data that nightlab downloads on request; they are not part of this
repository or its wheel. The ONNX packages come from the
[darktable-ai](https://github.com/darktable-org/darktable-ai) releases. Archive entries
(`.dtmodel`, a zip) are verified against their SHA-256, the needed members are extracted into
the cache and each member is verified against its own SHA-256; archive entries with unsafe
paths are refused.

The default pipeline needs none; tools that do declare it, and nightlab handles it before
the run starts:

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

### Storage

A processing step writes a new full-size file for every photo (a 16-bit TIFF, about 115-145 MB
for 24 MP), so keeping every step's result would take several hundred MB per photo. By default
nightlab keeps only the latest one:

```toml
[storage]
keep_intermediates = false   # true: keep the files of every step
clean_delivered = true       # remove a photo's intermediate files once it is delivered
tiff_compression = "deflate" # lossless; "lzw" or "none"
min_free_gb = 5              # stop the run when less is free (0: no minimum)
```

- When a step has published a photo's new file, the older files of that photo that *nightlab
  itself wrote* into the step folders before it are deleted. Nightlab records what it writes
  (`OUT/.nightlab/published.json`: inode, size and modification time), and only a file that
  still matches its record is deleted. A file you placed, restored or saved over is never
  deleted, nor is anything in `01_import`, in `02_cull`, in a step set to `"manual"` or `"none"`,
  in `_rejected/`, any symlink (never followed), or an original. The highest folder that holds
  the photo still tells where it is. Files of jobs from older versions have no record and stay.
- Links of `none` steps (and of steps that passed a file on) that pointed to a file nightlab has
  just deleted are removed too (only those: a link you made by hand stays); so a photo whose latest file you delete is
  processed again from the earliest source that is left.
- When a photo is delivered, its remaining intermediate files that nightlab wrote in those step
  folders are deleted as well.
- `keep_intermediates = true` also turns the cleanup on delivery off, unless you set
  `clean_delivered = true` explicitly.
- TIFFs written by nightlab are compressed losslessly (Deflate with a horizontal predictor).
  Noisy photographic data compresses only by about 15-20 %, so most of the savings come from the two
  rules above. Compression costs a few seconds per 24 MP file.
- Before every step and before every output the free space of the job's disk is checked (and
  that of the output folder when it is on another disk). Room for the estimated size of the next
  output must be left on top of `min_free_gb`; otherwise the run stops with `not enough disk space: N GB free, need about M GB` and a partial report
  (`last_run.stopped`). A write that fails with "no space left on device" stops the run the same
  way instead of failing every remaining photo; if the partial report cannot be written either,
  that is only a warning and the disk-space message still comes first. Run again after freeing
  space. `import = "copy"` checks the room for the copies before it starts.

**Restore and redo.** To get a photo's earlier result back, put a file with the same name stem
into the step folder you want to continue from (any folder; the photo continues after the
highest folder that holds it) and run again. Files you place are never deleted by the cleanup.
To redo a photo from scratch, delete its file in the output folder (and any file you restored):
as long as nothing of it is left in a step folder it is processed again from the import.

Expected disk use per 24 MP photo (compressed TIFF about 125 MB):

| Setting | While a photo is in progress | After delivery |
|---|---|---|
| default | one TIFF (about 125 MB), two or three during a step | the JPEG only (5-10 MB) |
| `clean_delivered = false` | one TIFF | one TIFF + JPEG |
| `keep_intermediates = true` | one TIFF per step that writes one (develop, local, style, ...) | the same, plus the JPEG |

`import = "link"` (the default) stores no copy of the originals; `import = "copy"` adds the size
of the RAW (about 25 MB). Steps set to `"none"` pass the file on as a symlink and use no space.
JPEG-only photos are written as JPEG (about 10 MB) between steps.

### Speed and memory

Expect roughly 20-30 s per 24 MP photo on an 8-core CPU for the default pipeline,
mostly the non-local-means denoise for ISO above 400. Peak memory is about 2 GB per photo
(photos are processed one at a time). The model-based tools add a few seconds per photo:
detection and segmentation run on reduced copies of the image, and lens correction and the
`sky` mask work on the full image in strips.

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
- Deleting an original while a tool is working on it is reported for that photo as
  `source file disappeared during processing`; only a changed size or time of an existing file
  counts as "modified its input".
- A full disk stops the run (see [Storage](#storage)).
- TIFF headers are checked before decoding: a header with a repeated tag, tags out of order, or
  other than 1, 3 or 4 samples per pixel is refused, the size is cross-checked with Pillow, and
  the decoder's own pixel limit (OpenCV) is set to the same 120 MP cap.

### Clean

`nightlab clean --output OUT` empties all step folders and removes the model answer cache
`vlm-cache/` (keeps the folders, `pipeline.toml`, `report.json`, `run.log` and the delivered
photos). It never follows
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
catalogue); needs that depend on the options can be returned by an optional
`requirements_for(options)` method as a mapping with the keys `packages`, `programs` and
`models`. Plugins can add models by exposing a `ModelSpec` (or a list of them) under the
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
- The local vision-language model runs in a `llama-server` that nightlab starts on `127.0.0.1`
  only (an external `endpoint` must be a loopback address); previews of your photos go to
  that server and nowhere else. External programs are started with argument lists, with
  timeouts, and never through a shell; the server's process group is killed at the end.
- Plugins are ordinary Python packages and run with your permissions. Install only plugins
  you trust.
- Images with more than 120 megapixels (`nightlab.tools.imageio.MAX_PIXELS`) are refused
  before they are decoded (TIFFs with samples wider than 16 bit too), and decompression-bomb
  warnings of Pillow are errors.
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
| `opencv-python-headless` | image processing, face detection (YuNet) | Apache-2.0 |
| `pillow` (11.3 or newer) | JPEG, WebP and AVIF reading and writing | MIT-CMU (HPND) |
| `exifread` | reading EXIF | BSD-3-Clause |
| `imagehash` (with `scipy`, `PyWavelets`) | perceptual hash for `series` and `duplicates` | BSD-2-Clause (BSD-3-Clause, MIT) |
| `lensfunpy` (bundles lensfun) | lens correction in `basic` | MIT; lensfun is LGPL-3.0, its lens database CC-BY-SA-3.0 |
| `onnxruntime` (extra `ai`) | running the ONNX models of `eyes`, `sky`, `aesthetic`, `nafnet`, SAM 2.1 and the AI raw denoise | MIT |
| `llama-server` (llama.cpp) | optional program for the `vlm_*` tools | MIT |
| `darktable-cli` (darktable) | optional program for `darktable` | GPL-3.0 |
| `exiftool` (12.38 or newer) | optional program for `metadata = "exiftool"` and burst information; older versions are refused (CVE-2022-23935) | Perl Artistic License / GPL |
| model files | see [Models](#models) | per model, shown by `nightlab models list` |

| Built-in tool | Python packages | Extra | External program | Model | Licence of the model |
|---|---|---|---|---|---|
| `link`, `copy`, `clahe`, `exposure`, `duplicates`, `lut`, `level`, `webp`, `avif` | base install | - | - | - | - |
| `jpeg` | base install | - | `exiftool` only for `metadata = "exiftool"` | - | - |
| `blur` | base install | - | - | `yunet` only for `use_faces` `"yes"` or `"auto"` | MIT |
| `series` | base install (`imagehash`) | - | `exiftool` optional (burst information) | - | - |
| `basic` | base install (`lensfunpy` for the lens correction) | - | - | - | - |
| `darktable` | base install | - | `darktable-cli` | - | - |
| `face_light` | base install | - | - | `yunet` | MIT |
| `eyes` | `onnxruntime` | `ai` | - | `yunet`, `face-landmarks`, `face-blendshapes` | MIT, Apache-2.0 |
| `sky` | `onnxruntime` | `ai` | - | `segformer-b0-ade` | NVIDIA Source Code License (non-commercial) |
| `aesthetic` | `onnxruntime` | `ai` | - | `nima-mobilenet` | Apache-2.0 (weights by idealo) |
| `adjust` | base install | - | - | `yunet` with `skin_guard = true` | MIT |
| `basic` with `denoise = "nind"` / `"okeinla"` | `onnxruntime` | `ai` | - | `rawdenoise-nind` / `rawdenoise-okeinla` | GPL-3.0 / GPL-3.0-only |
| `nafnet` | `onnxruntime` | `ai` | - | `denoise-nafnet` | MIT |
| `vlm_judge`, `vlm_series`, `vlm_crop` | base install | - | `llama-server` (not needed with an `endpoint`) | `qwen3-vl-8b-q4km`, `qwen3-vl-8b-mmproj-f16` | Apache-2.0 |
| `vlm_edit` | base install | - | `llama-server` (not needed with an `endpoint`) | the two above, `yunet` unless `skin_guard = false` | Apache-2.0, MIT |
| `vlm_local` | base install, `onnxruntime` with `mask = "sam"` | `ai` | `llama-server` | the two above, `sam21-small` with `mask = "sam"`, `yunet` unless `skin_guard = false` | Apache-2.0, MIT |
| `sky` with `mask = "sam"`, `face_light` with `faces = "sam"` | `onnxruntime` | `ai` | - | `sam21-small` | Apache-2.0 |

Install the extra with `uv sync --extra ai` or `pip install "nightlab[ai]"`. The
`mediapipe` package is deliberately not used: it would pull in a second OpenCV build that
clashes with `opencv-python-headless`.

The SegFormer model is licensed for non-commercial use only; the other models and
libraries allow private and commercial use. Licences are quoted from the packages' metadata
and the model pages; check the upstream projects for the authoritative text.

## Licence

MIT, see [LICENSE](LICENSE).

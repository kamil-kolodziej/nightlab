# nightlab tools reference

How each built-in tool works and all its options. The overview and the default pipeline are in
the [README](../README.md#built-in-tools). Options go into `[options.<tool>]` of the pipeline
file; an option that is not set has the default given here.

## Import, cull, develop, local, style, crop and export tools

### `import`: `link` and `copy`

`rename = "none" | "date"` (default `"none"`). With `"date"` every file name is prefixed
with the capture time, `YYYYMMDD-HHMMSS-<original name>`, read from the EXIF
`DateTimeOriginal`; both files of a RAW+JPEG pair get the same prefix, taken from the RAW if
there is one. A photo without a capture time keeps its name (a warning is logged). If two
files would end up with the same name, the job is not created.

### `blur`

Scores `sharpness` and rejects photos below a threshold. The score is the sharpness of the
sharpest part of the picture: the variance of the Laplacian of the sharpest tile of an 8x8
grid, divided by the square of the contrast of that tile and scaled to a contrast of 50
grey levels, so that the numbers stay in the same range as before. The contrast is divided
out because the amount of detail says nothing about how sharp it is: a picture with a lot
of contrast is not sharp when all its edges are blurred, and a picture with little contrast
(fog, a small subject on a plain background) is not blurry when its edges are sharp. A tile
without a real edge says nothing about the sharpness and is skipped; the picture is filtered
with a median filter first, so that the noise of the sensor does not count as detail. The
score is measured on a preview with a long side of 1500 px, taken from the first source that
is large enough: camera JPEG, working file, embedded RAW thumbnail, half-size RAW decode.
Options:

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
- `min_luma = <number>` (default 8): a photo with a lower mean brightness is too dark to
  judge the sharpness - it is underexposed, not out of focus - and is not rejected as
  blurry. The `exposure` judge gives the true reason for such a photo.

### `exposure`

Reports `clipped_highlights` (percent of pixels at least 250 of 255 in luma),
`clipped_shadows` (at most 5) and `mean_luma`. It rejects only extremes. The limits per
`strictness` (`"low"` default, `"medium"`, `"high"`) are: highlights above 40 / 25 / 15 %,
shadows above 90 / 75 / 60 %, mean luma below 8 / 15 / 25 or above 247 / 240 / 230.
`max_highlights`, `max_shadows`, `min_luma` and `max_luma` override single limits.
Moderate clipping (highlights above 5 %, shadows above 15 %) only adds a hint such as
"8 % highlights clipped".

### `eyes`

Detects faces (YuNet), reads the eye blink scores of up to `max_faces` faces (default 5;
faces narrower than 40 px are skipped) with the MediaPipe face landmark and blendshape models
(converted to ONNX, run by onnxruntime; the `mediapipe` package is not used) and reports
`eyes_open` = 1 minus the larger blink score of the largest face. Only the largest face
decides: the photo is rejected if both its eyes are closed (blink at least `blink_threshold`,
default 0.6; `strictness = "medium"` or `"high"` lower it to 0.5 or 0.4). If that face has no
usable landmarks the photo is kept with a hint. Closed eyes of a smaller face only add a hint.
Photos without a face are kept and get no score.

Two cases keep a photo with closed eyes (the owner's decision, #15):

- the person is laughing: the blendshapes show an open mouth and a smile at the same time
  (the laugh score is the smaller of the two); the score must be at least `laugh_threshold`
  (default 0.35);
- the photo shows a group of people: one person with closed eyes does not spoil a photo of
  many people. A photo of a group in which every face that could be read has closed eyes is
  rejected as before.

### `duplicates`

Frames whose perceptual hash is within `hash_distance` (default 4) of the first frame of a
group (names in alphabetical order), whatever their capture times, form a group. The best
frame stays; the others are rejected as `duplicate of <best photo>`. It reports
`duplicate_group`, `duplicate_size` and the quality of the file (`source_kind`,
`source_pixels`, `source_size`).

The **source of the photo decides first**: a RAW before a TIFF before a JPEG, a bigger
resolution before a smaller one and a bigger file before a smaller one (at the same
resolution a bigger file is a better compressed one). A copy of a photo otherwise looks
sharper than the original, because the artefacts of a JPEG raise the sharpness that is
measured on a preview, so the scores of the preview cannot decide. Only between photos of
the same quality the ranking is lexicographic over `rank_by` (default `["eyes_open",
"sharpness"]`, like `series`), using the scores of earlier tools; a score missing for any
photo of the group is not used, and if nothing is left `duplicates` measures the sharpness
itself. With `prefer_source = false` the old order is used: only the scores of the preview
decide.

### `series`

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
sharpness itself. The kind and the resolution of the file decide before the scores (a RAW
before a JPEG, a bigger picture before a smaller one); the size of the file is not compared
here, because the shots of a moment are different pictures and their size says more about
the content than about the quality. With `prefer_source = false` only the scores decide. It
reports `series_id` and `series_size` for photos in a series.

If `exiftool` is installed, burst information of the camera is used as well
(`use_exiftool = "auto"`, the default; `"no"` never runs it): shots with the same burst
identifier, or consecutive sequence numbers in a continuous drive mode, stay in one moment
even if they are further apart than `moment_seconds`. Without exiftool only the capture times
count.

### `aesthetic`

Reports `aesthetic`, the mean of the 1-10 score distribution of the NIMA (MobileNet)
model, for ranking. It never rejects unless `reject_below` is set (a number from 1 to 10).

### `basic` and `darktable`

`basic` corrects the lens (`lens_correction = true`, the default): distortion, lateral
chromatic aberration and vignetting from the [lensfun](https://lensfun.github.io/) database,
looked up by the EXIF camera and lens name and applied in linear light before tone mapping.
A lens that is not in the database leaves the photo as it is and adds the hint
`lens not in lensfun database: <name>`. `lens_correction = false` switches it off. The
report says what really happened: `lens_correction` is `true` only when a profile was used
(then `lens_profile` names it), otherwise it is `false` and `lens_correction_reason` says
why nothing was corrected.

When the lens of the photo is not in the database, nightlab looks for it in two more ways:

- the profile of the same lens without the version at the end of its name (`E PZ 16-50mm
  F3.5-5.6 OSS II` -> `E PZ 16-50mm F3.5-5.6 OSS`). The optics of the two versions are not
  the same, so the correction is an approximation: the report then says
  `lens_profile_approximate: true` and the hint names the close model that was used;
- the profile named in the configuration (`lens_profiles`), a table of the lens name (as the
  EXIF data writes it) and the profile to use for it:

  ```toml
  [options.basic]
  lens_profiles = { "E PZ 16-50mm F3.5-5.6 OSS II" = "Sony E PZ 16-50mm F3.5-5.6 OSS" }
  ```

  This is the place for your own profile (a profile you added to the lensfun database).
  The exact profile of the EXIF name wins over the configured one, and the configured one
  wins over the close model.

If none of the three finds a profile, the hint says what to do: a newer lensfun database
may have the lens (`lensfun-update-data`), or a profile can be named in `lens_profiles`.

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

### `adjust` and `nafnet`

`adjust` applies the same fixed adjustments to every photo (tiff or jpeg in, the same kind
out; 16 bit and the ICC profile are kept). Exposure and white balance are gains in linear
light; highlights, shadows, whites and blacks are smooth luminance-masked gains that keep the
hue; contrast is an S-curve around mid grey; saturation and vibrance scale the chroma in
OkLCh. Pixels that would leave the gamut are scaled back along their colour, so a strong warm
`temperature` can lower the luminance of bright highlights a little. All values are
0 (no change) unless set: `exposure_ev` from -2 to 2, every other control from -1 to 1. It is
the light alternative to `vlm_edit` and its building block. `skin_guard = true` (default
`false` here) turns on the [skin guard](#skin-guard) for the fixed values.

`nafnet` denoises an RGB image with NAFNet (SIDD weights) in 768 px tiles. It follows
darktable's contract: sRGB input, and for images with large near-black areas a square-root
boost in linear light that is undone afterwards. `strength` (0 to 1, default 1) blends with
the original. Use it for JPEG-only photos or as an extra pass.

### `face_light` and `sky`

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

### `lut` and `level`

`lut` applies a 3D LUT from a `.cube` file (`file`, required; `~` is expanded) with trilinear
interpolation, blended by `strength` (0-1, default 1). `file` must be an absolute path
(or start with `~`), because a relative path would depend on where nightlab is started. The
LUT is applied to the sRGB-encoded image, as most creative LUTs expect. 1D LUTs and
unknown keywords in the file are not supported. A missing or invalid file is a configuration
error. The file is read line by line and limited to 16 MiB. Expect about 10 s per 24 MP photo
(numpy, in strips).

`level` detects the dominant near-horizontal line, within `max_angle` degrees (default 5)
of horizontal. Two ways of finding it are used: lines with Canny and a probabilistic Hough
transform on a reduced copy, and the strongest horizontal boundary by the vertical gradient
(the sky/land border, which is a small step in brightness in the haze and therefore no edge
at all). When the fixed Canny thresholds find nothing, the thresholds follow the brightness
of the picture (the median), so that a dark picture is looked at with dark thresholds. Both
ways say how much of the width the horizon covers; the better of the two is the confidence.
If the lines agree well enough (`min_confidence`, default 0.5, relative to the image width)
it rotates by the median angle and crops to the largest rectangle of the original aspect
ratio that has no empty borders. The agreeing lines must form one dominant line: parallel
stripes (floorboards, fences) are not mistaken for a horizon. When the two ways find
different lines, the more confident one wins; if they are equally confident the picture is
left alone. Otherwise the file is unchanged with the hint `horizon not detected`.

### `jpeg`, `webp`, `avif`

Options: `quality` (JPEG 92, WebP 90, AVIF 75), `sharpen` (0-2, default 0.3), `gps`
(`"keep"` or `"strip"`), `max_side` (reduce the long side to at most this many pixels, never
enlarges) and `metadata = "basic" | "exiftool"` (default `"basic"`). `"exiftool"` copies all
metadata from the RAW (or else the camera JPEG) with exiftool, sets Orientation to 1 and
removes embedded previews; it needs `exiftool` on the `PATH`, version 12.38 or newer (older ones have a code-execution
flaw, CVE-2022-23935; nightlab checks `exiftool -ver` before the run). WebP and AVIF files are an
output format: they are delivered like JPEGs but never imported from an input folder.
WebP is limited to 16383 pixels per side; a larger image is reduced to that, with a hint. AVIF
needs a Pillow build with AVIF support (the usual wheels have it).

## Local vision-language model

Setup, the `[vlm]` table and an overview are in the [README](../README.md#local-vision-language-model).

### The tools

- `vlm_judge` (cull): scores `vlm_technical` and `vlm_aesthetic` (1-10) and `vlm_eyes_closed`
  (0-1, confidence times closed). By default it rejects only a photo whose main face has closed
  eyes with confidence of at least 0.8 (`reject_eyes = true`, `eyes_confidence = 0.8`); rejecting
  by a low technical score is off unless `reject_technical_below` (1-10) is set. Reasons start
  with `vlm:`. Put it before `vlm_series`, or use `rank_by = ["vlm_aesthetic"]` with `series`.
  Closed eyes do not reject a photo when the person is laughing or when the photo shows a
  group: the model says how many people are in the photo and whether the main person is
  laughing, and such a photo is kept with a hint.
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
  and applied once to the original, after the [skin guard](#skin-guard) (`skin_guard = true`).
  `max_temperature = 0` or `max_tint = 0` means "never touch".
  The numbers the model gives are changes, not totals: they are added to the corrections of
  the earlier rounds. A correction of an earlier round that turns out to be too strong is
  undone when the model names it in the `undo` list of its answer (the prompt asks for it);
  the undone controls are listed in the report.
  The white balance of the photo is measured outside the model (the brightest pixels, in linear
  light) and given with every question as the neutral reference point. The model may move the
  white balance only towards that point and never past it: a photo that is warm may be cooled,
  a photo that is cold may be warmed, a photo that is already neutral keeps its white balance.
  The measurement and the limits are in the report (`white_balance.measured_cast`);
  `white_balance_guard = false` leaves the white balance to the model alone.
- `vlm_local` (local): up to `max_regions` (default 3) edits of `sky`, `main_subject`, `faces`
  or `background` with `exposure_ev`, `contrast`, `saturation` and `temperature`, clamped by
  `max_exposure` (0.7) and `max_other` (0.4). The model gives each box as integers on its own
  0-1000 grid (boxes already given as 0-1 fractions are accepted, with a hint); a box that
  lies outside the picture is not turned into a SAM prompt. The temperature of `faces` and
  `main_subject` is never changed (clamped to 0 and recorded), and the [skin
  guard](#skin-guard) (`skin_guard = true`) checks the result. Masks come from SAM 2.1 prompted with the box
  (`mask = "sam"`), refined at the edges with a guided filter, or soft boxes (`mask = "box"`,
  no SAM model); an unusable SAM mask falls back to the box and is reported.
  A sky edit is only applied when it is really the sky: the photo must not have been taken
  indoors (the scene description of `vlm_judge` is used when it is there) and the mask must
  cover enough of the picture and reach the top of it. A window or a picture on the wall is
  not the sky, and a dropped sky edit is reported and hinted.
  The report says how much of the picture every mask covered (`coverage`, a share of the
  picture); when a SAM mask was rejected, `sam_coverage` says how much it covered.
- `vlm_crop` (crop, off by default): proposes a crop (at most `max_crop` = 15 % per side, keeping
  the aspect ratio unless `free_aspect = true`) and confirms or vetoes the level correction that
  `level` would apply (the answer `none` while a tilt was found counts as a veto, that is no
  rotation). Its own `max_angle` and `min_confidence` options work as in `level`.
  If the model fails only the level correction is applied.

### Answers, retries and fallbacks

The model answers in JSON that is constrained by a schema and checked again by
nightlab (types, ranges). Requests use temperature 0 and a fixed seed. An answer that is
invalid, out of range, truncated or late is asked again up to two times, then the tool falls
back to its non-model behaviour (keeps the photo, ranks by scores, leaves the image alone, ...).
**Every retry and every fallback is shown**: the console always prints a list `vlm problems`
(it is not hidden by `--no-hints`), the summary table gets a `vlm` column with the number of
fallbacks per step, and `report.json` lists them in `last_run.vlm.problems` (photo, tool, step,
attempt, kind - `invalid_json`, `out_of_range`, `timeout`, `server_error`, `clamped`,
`bad_mask`, `foreign_text` -, detail and what was done). `last_run.vlm` also has the model, the
server's start and stop times, the number of requests and the cache hits, and `last_run.applied`
lists, per photo, step and tool, the parameters that were actually applied (adjustments, regions,
crop, denoise) with the model's reasons, so a result can be explained.

### The language of the answers

Every prompt asks the model to write in English. A model that slips into another language (a
Chinese word in a rationale, for example) is cleaned up: the characters that are not part of a
Latin text are removed from the answer (the English text around them is kept) and the change is
shown as a `foreign_text` problem in `last_run.vlm.problems`, with the names of the fields that
were cleaned. The notes about a photo (`subject`) are cleaned the same way, so a word in another
language cannot reach a later prompt.

### Server handling

nightlab starts one `llama-server` per run on `127.0.0.1` and a free port, only when a
question has to be asked (answers found in the cache need no server), waits for it to be
ready, uses it for all photos and stops it at the end, also on errors and interrupts.

An `endpoint` must be a loopback address (`127.0.0.1`, `::1`, `localhost`); anything else is a
configuration error, and nightlab then neither starts nor stops a server. A server that cannot
be started or reached stops the run with a clear message.

Each run gives its `llama-server` a random API key through the environment
(`LLAMA_API_KEY`, never the command line) and sends it with every request; a server on the port that
answers without it is refused as foreign. For an external `endpoint` set `api_key_env` to the name of
an environment variable that holds its key. The server's log (`OUT/.nightlab/vlm-server.log`, the
previous one is kept as `.log.1`) and pidfile are created without following symlinks (mode 0600);
cache entries, notes and the pidfile are read without following symlinks and without blocking on
special files, and at most 1 MiB. A stale server found through the pidfile is only signalled if its
pid, start time and command name match, and its process group only if it leads one that is not
nightlab's own. Model notes shown to later prompts are reduced to one line of plain text.
`nightlab clean` also removes the pidfile and the logs.

nightlab checks before every request that the server process is alive; a
dead server, or a server that does not answer three questions in a row, stops the run with the
tail of the server's log (`OUT/.nightlab/vlm-server.log`, trimmed to a few MB). A request that
times out restarts the server, so a generation that never ends cannot block it. A server that
nightlab started must report the expected model before it is used. The server also dies with
nightlab if nightlab is killed (`SIGKILL`, out-of-memory): on Linux the kernel is asked to
terminate it (`PR_SET_PDEATHSIG`), and a pidfile (`OUT/.nightlab/vlm-server.pid`, pid plus start
time) lets the next run stop a leftover `llama-server` before it starts. With `gpu_layers = 0`
the projector also stays on the CPU (`--no-mmproj-offload`).

### Cache and prompts

Valid answers are cached in `OUT/.nightlab/vlm-cache/`, keyed by the preview's
content, the prompt id and version, the model and the schema, so a re-run never asks again.
`nightlab clean` removes the cache.

Prompts are English package resources (`src/nightlab/vlm/prompt_files/`). Each starts with a
`version: N` line that is part of the cache key, so raising a version makes the cache ask again.

### Skin guard

White balance changes on a whole photo easily turn skin orange, so `vlm_edit` and `vlm_local`
(and, if asked, `adjust`) are held back by a **skin guard** that needs no further question to
the model. After the edit has been decided, faces are detected (YuNet, on a copy reduced to
1024 px) and the skin colour in the middle of every face is measured before and after the edit
(the median of the OkLab a and b of skin-like pixels, as a hue angle and chroma in OkLCh).
Only the colour edits are judged: the result is compared with a baseline that has the same
exposure, contrast and tone edits but no temperature, saturation or vibrance, not with the
original (brightening a dark face changes its chroma, which is not a colour problem). If the
result is not acceptable, temperature, tint, saturation and vibrance of the edit are scaled to
75 %, 50 %, 25 % and finally 0 until it is; a face that can be measured in the baseline but
not after the edit fails that strength. Acceptable means:

- the skin stays inside a natural range: hue 20-80 degrees and chroma up to 0.13 (typical
  skin is at hue 30-76, chroma 0.05-0.115);
- the edit raises the chroma by at most 0.015 and pulls the hue towards orange (57 degrees) by at
  most 4 degrees, unless the skin started above 57 degrees and stays in the natural range
  (correcting a yellow cast, 75 to 60 degrees, is allowed);
- skin that already lay outside the range (lit by warm lamps) may not get worse, and anything
  that moves it away from orange is fine.

When the edit is not acceptable but the skin can be pulled back into the natural range, the
edit is kept and the **skin is corrected**: the hue is rotated and the chroma reduced, only
on the pixels that look like skin (a soft mask around the face), by at most
`max_correct_hue` degrees and `max_correct_chroma`. The correction never adds colour, so a
black and white photo cannot get a cast; a photo whose mean chroma is below
`monochrome_chroma` gets no colour edits at all.

All the thresholds above live in the `[skin]` table of the pipeline file (see the README);
they are written into the report with every measurement, so a run can be looked at afterwards.

Photos without faces are not touched by the guard. The outcome is stored in
`last_run.applied` as `skin_guard` (faces, `before` and `after` as hue and chroma per face,
`baseline`, `target`, `scaled_temperature_from` and `to`, the `corrections` that were applied
and the `thresholds` that fired) and a hint says when an edit was reduced. The face
model `yunet` is a requirement of these tools unless `skin_guard = false`.

`nightlab skin` shows the same numbers as a table: `nightlab skin --job OUT` reads them from
the report of a run, `nightlab skin PHOTO...` measures the photos themselves. It is the way
to calibrate the thresholds: compare the numbers with the photos and change `[skin]`.

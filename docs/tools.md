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
files would end up with the same name, the job is not created. The same holds for photos
whose names differ only in letter case (`IMG_1.ARW` and `img_1.arw`, or `IMG_1.ARW` and
`img_1.JPG`), on every filesystem: on a case-insensitive disk such as NTFS or exFAT they would
be one name. With `rename = "date"` the new names count.

### `blur`

Scores `sharpness` and rejects photos below a threshold. The score is the 90th percentile of
the Laplacian variance over an 8x8 grid of tiles, so a sharp subject in front of a soft
background should count as sharp. It is measured on a preview with a long side of 1500 px,
taken from the first source that is large enough: camera JPEG, working file, embedded RAW
thumbnail, half-size RAW decode. Options:

- `strictness = "low" | "medium" | "high"` (default `"low"`: only obvious cases) sets the
  threshold to 50, 80 or 120;
- `threshold = <number>` overrides the strictness;
- `use_faces = "auto" | "yes" | "no"` (default `"auto"`): when a face is found, a photo is
  also kept if the largest face is sharp (`face_sharpness`, the Laplacian variance of the
  face reduced to 256 px; faces whose shorter box side is under 48 px of the preview are ignored). `"auto"`
  does this only if the `yunet` model is already downloaded, `"yes"` requires it (and
  downloads it before the run), `"no"` never looks for faces.
  The report gets a `faces` score (the number of faces found) whenever detection ran; in
  `"auto"` mode without the model a single hint tells you how to download it;
- `face_threshold = <number>`: the limit for `face_sharpness`; the default follows the
  strictness (25, 40 or 60).

A photo whose preview is far too dark (mean luma below 8) or too bright (above 247) has no
measurable sharpness: the noise or the clipped areas decide the score. If such a photo fails
the sharpness test, `blur` rejects it with the reason "too dark to judge the sharpness (mean
luma 4)" (or "too bright ...") instead of "blurry (...)"; it does not say the photo is out of
focus. A photo that passes the test is kept as usual. The two limits are the default (`"low"`)
mean luma limits of `exposure`; `blur` always uses these defaults, whatever options
`exposure` has. With `exposure` listed before
`blur`, `exposure` rejects such a photo first with its own reason.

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
faces whose shorter box side is under 40 px are skipped) with the MediaPipe face landmark and blendshape models
(converted to ONNX, run by onnxruntime; the `mediapipe` package is not used) and reports
`eyes_open` = 1 minus the larger blink score of the largest face. Only the largest face
decides: the photo is rejected if both its eyes are closed (blink at least `blink_threshold`,
default 0.6; `strictness = "medium"` or `"high"` lower it to 0.5 or 0.4). If that face has no
usable landmarks the photo is kept with a hint. Closed eyes of a smaller face only add a hint.
Photos without a face are kept and get no score.

### `duplicates`

Frames whose perceptual hash is within `hash_distance` (default 4) of the first frame of a
group (names in alphabetical order), whatever their capture times, form a group. The best frame
stays; the others are rejected as `duplicate of <best photo>`, but only those that are
themselves within `hash_distance` of the best frame. A frame that is close to the first frame
but farther from the best one is grouped again with the other such frames (by the same rule)
and may be rejected for the best of that group. It reports `duplicate_group` and
`duplicate_size` (the best frame and the frames rejected for it). A frame that lacks a
`rank_by` key that others of its group have ranks below all of them on that key; the best frame
of the group then gets one hint naming the key and those frames. A key that no frame has is
ignored.

The best frame is chosen in this order:

1. The better source kind (RAW, then TIFF, then JPEG), so a RAW beats its JPEG twin. The kind
   comes before the resolution: a small TIFF export beats the full-size JPEG of the same frame.
2. Among the same kind, the resolution, read from the JPEG or TIFF header (a RAW's is not
   read, and a file whose header cannot be read counts as unknown and is not dropped for it):
   a file with at least 10 % fewer pixels than the largest one is out, so an original beats a
   downscaled copy.
3. The scores of `rank_by` (default `["eyes_open", "sharpness"]`, like `series`), key by key.
   Scores within 5 % of the best score of a key count as equal (`series` ranks strictly, with
   no margin). The same margin applies when `duplicates` measures the sharpness itself because
   no `rank_by` key is available.
4. The larger file, then the first name.

The file size therefore only decides between frames that are equal on the scores, so a
re-encode at a lower quality whose artefacts add a little apparent sharpness does not beat the
original, and a larger file never beats open eyes. The hint about a missing `rank_by` key only
names frames that were compared on the scores (steps 1 and 2 may already have decided).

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
for some photos of the moment ranks those photos below all that have it on that key (if a
moment with more than `keep` photos has such photos, the best photo gets one hint naming the
key and those photos). A key that no photo of the moment has is ignored, and if no key is left
`series` measures the sharpness itself. It reports `series_id` and
`series_size` for photos in a series.

If `exiftool` 12.38 or newer is installed, burst information of the camera is used as well
(`use_exiftool = "auto"`, the default; `"no"` never runs it): shots with the same burst
identifier, or consecutive sequence numbers in a continuous drive mode, stay in one moment
even if they are further apart than `moment_seconds`. Without exiftool only the capture
times count. An older exiftool is never run (CVE-2022-23935); then only the capture times
count as well, and a single hint says that the burst information was not used.

### `aesthetic`

Reports `aesthetic`, the mean of the 1-10 score distribution of the NIMA (MobileNet)
model, for ranking. It never rejects unless `reject_below` is set (a number from 1 to 10).

### `basic` and `darktable`

`basic` corrects the lens (`lens_correction = true`, the default): distortion, lateral
chromatic aberration and vignetting from the [lensfun](https://lensfun.github.io/) database,
looked up by the EXIF camera and lens name and applied in linear light before tone mapping.
`lens_correction = false` switches it off.

Sony cameras store the distortion and chromatic aberration of the lens at the settings of the
shot in the ARW file. When lensfun has no camera, lens or calibration data for the photo, `basic`
corrects with these data instead (for example the `E PZ 16-50mm F3.5-5.6 OSS II`). The picture is
enlarged or reduced just enough to fill the frame, like the camera's own JPEG. Vignetting is then
not corrected and the `vignetting` option has no effect, because the meaning of the stored
vignetting data could not be confirmed. The lens must be named in the EXIF data and the focal
length known. Without such data the photo stays as it is and gets a hint such as
`lens not in lensfun database: <name>`.

The report (`applied`, `develop.basic`) records what really happened: `lens_correction` is
`true` only when a correction was applied, and then `lens_profile` holds the name of the
lensfun profile used, or `Sony correction data in the RAW (distortion, chromatic aberration)`.
When the option is on but nothing was corrected (no data in the RAW and lens or camera not in
the database, lens not named in the EXIF data, focal length unknown, `lensfunpy` missing or the
lensfun database unusable, no calibration data, or a profile with vignetting data only while
`vignetting = 0`), `lens_correction` is `false` and `lens_correction_reason` holds the hint
text. With `lens_correction = false` there are no further keys.

`vignetting` (a number from 0 to 1, default `0.5`) sets the strength of the vignetting
correction: each pixel is multiplied by `1 + vignetting * (gain - 1)`, where `gain` is the
full lensfun correction. `0` leaves the vignetting alone and `1` applies the full
correction. The default is a deliberately partial correction that keeps some natural
vignetting, so the corners are not lifted to the brightness of the centre. Distortion and
chromatic aberration are always corrected fully.

The tone curve is a filmic (ACES) fit applied to each channel, which sets the contrast and
saturation. On its own it also turns hues (skin drifts towards yellow, by about 4 degrees), so
`basic` keeps the lightness and chroma of the curve's result and takes the hue of each colour
from the linear input. Where that colour does not fit in sRGB it is clipped, and the hue can
differ slightly there. The yellow shift that comes from LibRaw's colour rendering, compared with
the camera JPEG, is not addressed.

Between the exposure gain and the curve, `basic` recovers bright highlights: a large gain can push
a bright object in a darker scene into the flat shoulder of the curve, where it turns into a flat
white shape. Where the local level (an edge-aware blur of the luminance) is above about 0.35
(scene-linear; the knee is 0.5, with a soft start), the detail around it is amplified, up to 2.2
times, and if the area is textured it is also lowered towards the knee. A smooth bright area, such
as a clear sky, is not lowered: there is nothing to recover and the photo would only get flatter.
All three channels of a pixel get the same factor, and pixels whose local level stays below 0.35
are unchanged. Known limits: along a moderate step in brightness near the knee (the edge of a shadow on a white
wall) the darker side gets a darker band, about 20 of 255 levels at the edge; small mid-tone
details in front of something much brighter also get darker; a bright area with fine texture can
end up darker than a smooth, less bright one next to it; a sky seen through very fine twigs gets a
little darker; fine noise in bright areas is amplified with the detail, and only the `nlm`
denoise, above ISO 400, runs after this step. There is no option for it.

`basic` meters exposure on the whole frame (the geometric-mean luminance goes to `target_key`)
and, when it finds faces, weights it towards them: the gain moves up to 60 % of the way (in EV)
from the whole-frame gain to the gain that puts the mean luminance of the faces at a mid-tone
(0.18, scene-linear). A face in front of a near-white background is therefore no longer left
dark, and a bright face pulls a dark scene down. The weight depends on how much of the frame
the faces cover (the sum of their boxes): 0 up to 0.1 % of the frame area, rising linearly to
the full 0.6 at 1.5 %, so a small face in a big scene hardly moves the exposure of the whole
frame. Faces are found with YuNet on a reduced copy (1024 px) and must be at least 3 % of the
image width, like for `skin` and `face_light`; up to five faces are measured, larger ones count
more. If no face is found at the whole-frame exposure (where a backlit face is darkest), it
looks once more on a copy lifted by 2 EV. A clipping guard keeps the brightest 1 % of the frame
from going above scene-linear 1.0 because of the faces, unless whole-frame metering already put
it higher; that is not display white (the filmic curve gives 0.80 there, sRGB about 0.91), it
limits how far the highlights go into the shoulder of the curve. Without faces, or without the
model (`nightlab models download yunet`; one hint per run says so), the result is the
whole-frame exposure. The gain stays within -3 and +3 EV. `face_light` still only closes what
remains of the gap after the global exposure. Known limit: a bright face in a dark scene pulls
the exposure down with no protection for the shadows. The report records `face_weight` (the
weight the faces really had, 0 to 0.6, 0 without faces), `face_gain_ev` (the EV the faces moved
the gain from whole-frame metering) and `face_gain_limited: true` when the guard (not the gain
limits) held the gain back, next to `exposure_gain_ev` (the final gain).

`darktable` runs `darktable-cli` and needs darktable installed. The RAW is copied into a
private temporary folder, together with darktable's configuration, cache and an in-memory
library, and sidecar writing is turned off: your originals and your darktable library are
never touched. Options:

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
minutes per 24 MP photo on an 8-core CPU for the AI denoise. At peak the AI raw denoise holds
about 65 bytes per pixel for a Bayer raw and about 85 for the linear variant, and `nafnet`
about 70, or 110 when it lifts deep shadows (roughly 1.6-2.6 GB for 24 MP and 4-6.6 GB for
60 MP, plus the decoded image); images above 60 MP are not given to them: `basic` falls back to `nlm` with a hint, `nafnet` fails the photo with a clear message.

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

### `clahe`

Contrast-limited adaptive histogram equalisation on lightness (L of Lab; clip limit 1.5, 8x8
tiles), blended with the original by `amount` (0-1, default 0.5). The histogram is built from
an 8-bit L computed in float, and the change it asks for is added to the float L, so the
strength no longer depends on OpenCV's coarse Lab quantisation or on the picture's size
(before, the quantisation suppressed the effect on smooth areas such as skies, which now get
a visible effect). Internally `amount` is scaled by 0.65, calibrated on a set of real photos
so that the summed local-contrast gain at `amount = 0.5` matches the old CLAHE's. Takes TIFF and JPEG; an embedded ICC profile is kept.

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

`level` detects the dominant near-horizontal line (Canny and a probabilistic Hough transform
on a reduced copy), within `max_angle` degrees (default 5) of horizontal. If the lines agree
well enough (`min_confidence`, default 0.5, relative to the image width) it rotates by the
median angle and crops to the largest rectangle of the original aspect ratio that has no
empty borders. The agreeing lines must form one dominant line: parallel stripes (floorboards,
fences) are not mistaken for a horizon. A rotated photo gets the hint
`level: rotated 3.0 degrees counter-clockwise (levelled)` (or `clockwise`); otherwise the file
is unchanged with the hint `horizon not detected`.

### `jpeg`, `webp`, `avif`

Options: `quality` (JPEG 92, WebP 90, AVIF 75), `sharpen` (0-2, default 0.3), `gps`
(`"keep"` or `"strip"`), `max_side` (reduce the long side to at most this many pixels, never
enlarges) and `metadata = "basic" | "exiftool"` (default `"basic"`). `"exiftool"` copies all
metadata from the RAW (or else the camera JPEG) with exiftool, sets Orientation to 1 and
removes embedded previews; it needs `exiftool` on the `PATH`, version 12.38 or newer (older ones have a code-execution
flaw, CVE-2022-23935; nightlab checks `exiftool -ver` before the run). WebP and AVIF files are an
output format: they are delivered like JPEGs but never imported from an input folder.
WebP is limited to 16383 pixels per side; a larger image is reduced to that, with a hint. AVIF
needs a Pillow build with AVIF support (the usual wheels have it); a Pillow without it is
refused before the run; the message gives the command that checks it, run with the Python
that runs nightlab (`<python> -c "from PIL import features; print(features.check('avif'))"`).

## Local vision-language model

Setup, the `[vlm]` table and an overview are in the [README](../README.md#local-vision-language-model).

### The tools

- `vlm_judge` (cull): scores `vlm_technical` and `vlm_aesthetic` (1-10) and `vlm_eyes_closed`
  (0-1, confidence times closed). By default it rejects only a photo whose main face has closed
  eyes with confidence of at least 0.8 (`reject_eyes = true`, `eyes_confidence = 0.8`). Such a
  photo is not rejected for its eyes if the main person is laughing or it is a group photo (3 or
  more people who are subjects of it); if it is kept, a hint says why. Rejecting by a low
  technical score, which also applies to such a photo, is off unless `reject_technical_below`
  (1-10) is set (a score below N is rejected, N itself is kept). Reasons start with `vlm:`. Put
  it before `vlm_series`, or use `rank_by = ["vlm_aesthetic"]` with `series`. The `eyes` judge has
  no laughing or group exception: placed before `vlm_judge`, it still rejects such a photo.
- `vlm_series` (cull): the options of `series` (the same moments) plus `group_size` (default
  4). Moments with more photos than `keep` are decided by the model; larger ones as a tournament
  of groups of `group_size`. For every group the model gives the `best` photo, `same_scene`
  (are all of them one scene?) and, if not, `also_keep`: the photos that show a genuinely
  different scene. Those are kept as well; the others are rejected with
  `vlm series: alternative to X - <reason>`, where X is the best shot of their own scene (a
  shot that lost to a photo the model later found to be another scene is an alternative in
  that scene). If the model says the scenes differ but names no
  photo, the whole group is kept. The shots found to be other scenes are then sorted among
  themselves in the same way (the same `keep`, up to two levels), so two shots of one other
  scene that happened to be in different groups are not both kept. If the model fails, the
  moment is ranked by scores like `series` does.
- `vlm_edit` (develop, after `basic`): up to `iterations` (default 2) rounds; each round the
  model sees the photo with the corrections so far (and the ISO, shutter time, aperture and focal
  length) and suggests more `adjust` parameters,
  or says it is done. The model has no white-balance controls (`temperature` and `tint` are not
  in its schema, prompt or answers; white balance comes from the camera and the develop step);
  its prompt asks for natural, neutral skin. The sums over the rounds are limited by
  `max_exposure` (1.0 EV) and `max_other` (0.6) and applied once to the original, after the
  [skin guard](#skin-guard) (`skin_guard = true`). The options `max_temperature` and `max_tint`
  of earlier versions are deprecated: they are still accepted, have no effect and log one
  warning per run; remove them.
- `vlm_local` (local): up to `max_regions` (default 3) edits of `sky`, `main_subject`, `faces`
  or `background` with `exposure_ev`, `contrast`, `saturation` and `temperature`, clamped by
  `max_exposure` (0.7) and `max_other` (0.4). The model gives each box as integers on its own
  0-1000 grid (boxes already given as 0-1 fractions are accepted, with a hint); a box that
  lies outside the picture is not turned into a SAM prompt. The temperature of `faces` and
  `main_subject` is never changed (clamped to 0 and recorded), and the [skin
  guard](#skin-guard) (`skin_guard = true`) checks the result. Masks come from SAM 2.1 prompted with the box
  (`mask = "sam"`), refined at the edges with a guided filter, or soft boxes (`mask = "box"`,
  no SAM model); an unusable SAM mask falls back to the box and is reported.
  The report lists each region with `coverage`, the share of the image (0-1) where the mask
  used is above 0.5, so a mask that covers nothing shows; when SAM returned a mask that was
  rejected, `sam_coverage` is the share it covered (it is absent when SAM could not produce
  a mask at all, for example for a box outside the picture).
  A `sky` edit is skipped, with a hint, when its mask is not plausible for a sky: the mask has
  to start within the top 20 % of the picture (rows holding at least 1 % of the width count)
  and its centre of mass has to lie in the upper half. So a mask in the lower half or a
  window low or in the middle of a wall is skipped, and so is a sky that is first visible
  below the top 20 % (under a tree canopy or eaves). The check is only geometric: a window
  high on a wall or a band along the ceiling can still pass. A sky down to a low horizon or
  filling the frame passes. The other regions are not affected.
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
`bad_mask` -, detail and what was done). `last_run.vlm` also has the model, the server's start
and stop times, the number of requests and the cache hits, and `last_run.applied` lists, per
photo, step and tool, the parameters that were actually applied (adjustments, regions,
crop, denoise) with the model's reasons, so a result can be explained.

### Server handling

nightlab starts one `llama-server` per run on `127.0.0.1` and a free port, only when a
question has to be asked (answers found in the cache need no server), waits for it to be
ready, uses it for all photos and stops it at the end, also on errors and interrupts.

With `gpu_layers` above 0, a `llama-server` started by nightlab that warns that it found no usable
GPU stops the run before that server gets a question, because it would answer on the CPU, about 20
times slower. nightlab does not look for GPUs itself: it searches the first 64 KiB of the server's
log for llama.cpp's warning `--gpu-layers option will be ignored`. Possible causes:

- there is no GPU device;
- no permission to open it (`/dev/dri/renderD*`), for example in an SSH session with nobody logged
  in at the screen: add your user to the group that owns the device, `render` or `video`, and log in
  again;
- llama.cpp was built without GPU support: use a Vulkan or CUDA build.

Set `[vlm] gpu_layers = 0` to run on the CPU on purpose. An external `endpoint` is not checked.
A llama.cpp built with the RPC backend (`GGML_RPC=ON`, as in the project's release binaries) never
prints this warning, so with such a build a fallback to the CPU is not noticed: if answers take
minutes instead of seconds, check which devices `llama-server --list-devices` shows.

An `endpoint` must be a loopback address (`127.0.0.1`, `::1`, `localhost`); anything else is a
configuration error, and nightlab then neither starts nor stops a server. A server that cannot
be started or reached stops the run with a clear message.

Each run gives its `llama-server` a random API key through the environment
(`LLAMA_API_KEY`, never the command line) and sends it with every request; a server on the port that
answers without it is refused as foreign. For an external `endpoint` set `api_key_env` to the name of
an environment variable that holds its key. An external `endpoint` is checked only through
its `/health` (which needs no key): nightlab does not verify the key, the model or the model
file behind it. A wrong key shows up as `HTTP 401` errors in the `vlm problems` list. It does not lead
to the usual fallback: every failed request is retried, a question whose three attempts all
fail counts as dead, and after three dead questions in a row the run stops with "the VLM
server stopped answering (3 questions in a row failed)". The answer cache is keyed by the model name in
`[vlm] model`, not by what the external server really runs: after changing the model behind
an endpoint, run `nightlab clean`, otherwise the answers of the old model are reused. The server's log (`OUT/.nightlab/vlm-server.log`, the
previous one is kept as `.log.1`) and pidfile are created without following symlinks (mode 0600);
cache entries and the pidfile are read without following symlinks and without blocking on
special files, and at most 1 MiB. A stale server found through the pidfile is only signalled if its
pid, start time and command name match, and its process group only if it leads one that is not
nightlab's own.
`nightlab clean` also removes the pidfile and the logs.

nightlab checks before every request that the server process is alive; a
dead server, or a server that does not answer three questions in a row, stops the run with the
tail of the server's log (`OUT/.nightlab/vlm-server.log`; trimming it to a few MB is best
effort and happens only when nightlab checks the server, before a request). A request that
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
result is not acceptable, temperature, saturation and vibrance of the edit are scaled to
75 %, 50 %, 25 % and finally 0 until it is; a face that can be measured in the baseline but
not after the edit fails that strength. `vlm_edit` and `adjust` change the whole photo, so
their edit is scaled as one (for `vlm_edit` only saturation and vibrance are held back, as it no
longer edits white balance). `vlm_local` judges and scales only the region edits whose mask
reaches the measured middle of a face (all of those by the same strength); a region edit that
does not, such as a sky above the people, keeps its full strength. Acceptable means:

- the skin stays inside a natural range: hue 20-80 degrees and chroma up to 0.13 (typical
  skin is at hue 30-76, chroma 0.05-0.115);
- the edit raises the chroma by at most 0.015 and pulls the hue towards orange (57 degrees) by at
  most 4 degrees, unless the skin started above 57 degrees and stays in the natural range
  (correcting a yellow cast, 75 to 60 degrees, is allowed);
- skin that already lay outside the range (lit by warm lamps or red stage light) may not get
  worse: unchanged skin is always fine, and anything that moves it away from orange is fine as
  long as its hue goes no further out of the range than it was.

Photos without faces are not touched by the guard. The outcome is stored in
`last_run.applied` as `skin_guard` (faces, `before` and `after` as hue and chroma per face,
`baseline`, `scaled_temperature_from` and `to`) and a hint says when an edit was reduced (for
`vlm_local`: which region edits). The face
model `yunet` is a requirement of these tools unless `skin_guard = false`.

# Changelog

## Unreleased

- **The report of a resumed run:** the data of a tool that ran again now replaces the data
  of the earlier run instead of being merged with it. Before, the report of a resumed run
  showed the old hint of a photo next to the new one and the parameters the tool did not
  apply any more (the old `tint` next to the new `temperature`, for example). The data of
  the photos the run did not touch is kept, as before.

- **Skin:** when the face model is missing the guard cannot find a face and does nothing -
  the skin was not protected and nobody knew. Every photo now gets a hint that says so, the
  report says it too and the log says it once.

- **The review page:** every photo of the job that is not delivered yet is shown, not only
  the ones of the import folder, and the picture of a photo is the most advanced file of it
  (the developed one), so the owner sees the photo as it looks now and not as the camera
  saw it.

- **The decisions of the owner:** a photo that is rejected in more than one step is taken
  back completely when the owner keeps it, and a photo that waits in the step before the
  export can be rejected too (before, both cases were refused).

- **Tests:** the test of the external programs waited for the killed process to be gone;
  the signal is asynchronous, so the check was sometimes too early and the test failed now
  and then.

- **Skin:** the correction of the skin touches only the pixels that look like the skin of
  the face: their hue has to be near the hue of the skin of that face. Hair, the background
  and the lips of another colour keep their colour, even when they lie inside the face box
  (before, the whole box was corrected, so a strongly coloured hair lost colour with the
  skin).

- **`nightlab review`:** a new command that shows the photos of a job in the browser
  (`nightlab review --job OUT`) and lets the owner decide which ones stay: every photo has
  a picture, what the judges said about it and the buttons *keep*, *reject* and *undo*.
  Every click is written into `OUT/.nightlab/selection.json` at once, and the next run
  follows the decisions: a photo that is kept is restored (even when a judge had rejected
  it) and a photo that is rejected is rejected with the reason "the owner rejected it in
  the review". The server listens on `127.0.0.1` only, the page is plain HTML without a
  script and the lock of the job is held only while a decision is written.

- **`[vlm] ubatch`:** the physical batch size of the model server can now be set (the
  `ubatch` option of llama-server). A smaller batch makes a GPU that hangs easier to
  survive. The installed server is asked about the option first, so a build that does not
  know it is started without it (with a warning) instead of refusing to start.

- **Tests:** an acceptance test on the test set of the workstation
  (`NIGHTLAB_TEST_SET=~/nightlab-testset pytest tests/integration/test_acceptance.py`).
  `expect.toml` next to the photos says what nightlab should do with every photo (kept,
  rejected, or not checked); the test runs the whole default pipeline and checks every
  expectation. The expectations stay with the photos, so that no name of a photo ends up in
  the repository. Tests with the real models (the face detector, the face landmark model
  and the blendshape model) run when those models are downloaded.

- **`nightlab compare`:** a new command that writes a before/after comparison of a job into
  a folder (`nightlab compare --job OUT -o DIR`): an `index.html` and a small JPEG of every
  photo (the original, the result and the two of them side by side). The page shows what the
  tools applied (read from `report.json`: the exposure gain, the lens correction and its
  profile, the parameters of the model, the skin guard and its measurements), the scores,
  the hints, the metadata of the original and the photos that were rejected with their
  reason. The page is a static file: no network, no scripts, nothing is uploaded.

- **`nightlab run`:** the console shows how far the run is: the step, the number of the
  photos of that step, the time since the start and the estimate of the time to the end
  (`develop 12/47  04:31  eta 12:10`). The line is erased before a warning is written and
  drawn again afterwards; when the output is not a terminal it is written now and then, so
  that the log of the run shows the progress too. A resumed run starts at the photos that
  are left. The new option `--no-progress` switches the line off.

- **`vlm_judge`:** closed eyes no longer reject a photo when the person is laughing or when
  the photo shows a group (the owner's decision, #15). The model now says how many people
  are in the photo and whether the main person is laughing; such a photo is kept with a
  hint. The prompt was versioned up, so the answers in the cache are asked again once.

- **`eyes`:** closed eyes no longer reject a photo when the person is laughing or when the
  photo shows a group (the owner's decision, #15). The blendshapes of the face say how much
  it looks like laughter (an open mouth and a smile at the same time; the new option
  `laugh_threshold`, default 0.35). In a photo of a group one person with closed eyes only
  adds a hint; a photo in which every face that could be read has closed eyes is rejected
  as before.

- **`basic`:** a lens that is not in the lensfun database is now looked up in two more
  ways. The profile of the same lens without the version at the end of its name (`... OSS
  II` -> `... OSS`) is used as an approximation (the report says
  `lens_profile_approximate: true`), and a profile can be named in the configuration
  (`[options.basic] lens_profiles = { "<lens of the EXIF data>" = "<profile>" }`) - the
  place for a profile of your own. When nothing is found, the hint says what to do: a
  newer lensfun database (`lensfun-update-data`) or a named profile.

- **Files:** every file nightlab writes is read back right after writing it. A file that
  cannot be decoded (a broken strip, a half written file) is written again, up to three
  times, and the tool that wrote it is run once more; a file that stays broken fails its
  photo with a clear message and the run goes on with the other photos. Before, a broken
  TIFF was published and only showed up much later.

- **VLM:** the answers are in English now. Every prompt asks for it, and a model that slips
  into another language (a Chinese word in a rationale) is cleaned up: the characters that are
  not part of a Latin text are removed and the change is shown as a `foreign_text` problem in
  `last_run.vlm.problems` (with the names of the fields that were cleaned). The prompts were
  versioned up, so the answers in the cache are asked again once.

- **Report:** a run that continues an earlier one does not lose its data. The `applied` data,
  the `scores` and the `hints` of the earlier runs are taken over into the new `last_run`, so
  that the report of a resumed run still says what the tools did with every photo. The data
  of a tool that ran again replaces the older data of that tool; the hints of a photo and a
  step are replaced too. A `report.json` that cannot be read is a warning, the run goes on.

- **`vlm_local`:** the report says how much of the picture every mask covered (`coverage`),
  and how much a rejected SAM mask covered (`sam_coverage`). Without it the open problem of
  the masks that cover nothing could not be checked.
- **`basic`:** the report says whether the lens was really corrected. `lens_correction` was
  the value of the option, so it said `true` even when no profile was found (no lensfun
  profile or no lens name in the EXIF data). It is now the result: `true` with the name of
  the profile in `lens_profile`, or `false` with the reason in `lens_correction_reason`.
- **`duplicates`:** the better copy of a photo is kept now. The copies were ranked only by
  the scores measured on a preview (`eyes_open`, `sharpness`), and the artefacts of a JPEG
  raise that sharpness, so a smaller copy (75 % of the size, JPEG q80) could beat the
  original. The source of the photo decides first: a RAW before a TIFF before a JPEG, a
  bigger resolution before a smaller one and a bigger file before a smaller one (at the same
  resolution a bigger file is a better compressed one). The scores of the preview decide
  between photos of the same quality. The new option `prefer_source = false` keeps the old
  order (only the scores of the preview). The `series` judge compares the kind and the
  resolution of the file the same way, but not the size: the shots of a moment are different
  pictures.
- **`blur`:** a photo that is too dark to judge is no longer rejected as blurry: it is
  underexposed, not out of focus, and the `exposure` judge gives the true reason. The limit
  is the new option `min_luma` (default 8, the same limit the `exposure` judge uses).
- **`blur`:** the judge no longer mistakes smooth content for blur. The score was the 90th
  percentile of the Laplacian variance over the tiles, which says how much detail a picture
  has and not how sharp it is: a picture in the haze, a photo with an intentional bokeh and a
  small subject on a plain background were rejected, while a blurry picture with a lot of
  contrast was kept. The score is now the sharpness of the sharpest part of the picture (the
  Laplacian variance of the sharpest tile, divided by the square of the contrast of that
  tile), the noise of the sensor is filtered out first and the tiles without a real edge are
  skipped. The numbers stay in the same range, so the thresholds (50, 80, 120) keep their
  meaning; it is worth a look at the real photos, because the new score is a different
  measure.
- **`level`:** a horizon in the haze is found now. The tool looks for the strongest horizontal
  boundary by the vertical gradient (the sky/land border) and not only for edges, so a soft
  horizon - a small step in brightness, which the fixed Canny thresholds never saw - is
  levelled too. When the fixed Canny thresholds find nothing, the thresholds follow the
  brightness of the picture. A picture without a single dominant boundary (parallel stripes,
  a smooth ramp) is still left alone.
- **`vlm_local`:** a sky edit is only applied when it is really the sky: the photo must not
  have been taken indoors (the scene description of `vlm_judge` is used when it is there) and
  the mask must reach the top of the picture and cover enough of it. A window of a room is no
  longer darkened and washed out.
- **`vlm_edit`:** a correction of an earlier round can be undone: the model names the
  control in the new `undo` list of its answer and the tool sets it back to zero (before,
  a model that wanted "exposure back to 0" returned an empty answer and the +0.3 EV stayed).
- **`vlm_edit`:** the white balance of the photo is now measured outside the model (the
  brightest pixels, in linear light) and given with every question as the neutral reference
  point. The model may move the white balance only towards that point and never past it, so
  a photo that is already neutral keeps its white balance instead of being cooled "to be
  safe". The measurement is in the report (`white_balance.measured_cast`); the new option
  `white_balance_guard = false` leaves the white balance to the model alone.

- **Skin:** the skin guard now corrects instead of only holding back. The skin of every face
  is measured in OkLCh (hue and chroma) against a natural range that is lower near the orange
  hue, the edit is scaled back when it would push the skin out of it, and skin that is still
  outside it afterwards is pulled back gently (the hue is rotated and the chroma reduced, only
  on the pixels that look like skin). The tint is guarded too, and a black and white photo
  gets no colour at all.
- **Skin:** every threshold is in the new `[skin]` table of the pipeline file
  (`hue_min`, `hue_max`, `chroma_max`, `orange_hue`, `orange_span`, `orange_penalty`,
  `max_chroma_gain`, `max_orange_shift`, `correct`, `max_correct_hue`, `max_correct_chroma`,
  `monochrome_chroma`), with the defaults that were used before.
- **`nightlab skin`:** a new command that shows the hue and the chroma of every face, before
  and after the processing, and the thresholds that fired - from a job
  (`nightlab skin --job OUT`) or from the photos themselves (`nightlab skin PHOTO...`).
- The report keeps more of the skin measurements: `skin_guard` has the `baseline`, the
  `target`, the `corrections` and the `thresholds` that fired.

## 0.4.1 (2026-12-09)

Released together with 0.4.

- **Storage:** only the latest intermediate file of a photo is kept and intermediates are
  removed on delivery, based on a record of the files nightlab wrote (`published.json`);
  Deflate-compressed TIFFs; a free-space check (`min_free_gb`) and a clean stop of the whole run
  when the disk is full.
- **`series`:** a moment is now a chain of frames at most `moment_seconds` apart, or one camera
  burst, limited by `max_span_seconds`; a frame starts a new moment only if it differs clearly
  from the one before it. The options `gap_seconds` and `hash_distance` were renamed to
  `moment_seconds` and `split_hash_distance` (the old names are an error that names the new
  one).
- **`vlm_series`:** `same_scene` and `also_keep`, so genuinely different scenes in one moment
  are kept, with a nested decision among them.
- **Skin:** prompt version 2 of `vlm_edit` (natural skin, no warming of scenes lit by warm
  lamps), `max_temperature` and `max_tint`, and a skin guard judged against a tone-only
  baseline.
- **`vlm_local`:** prompt version 2, boxes on the model's 0-1000 grid, no temperature change on
  faces or the main subject.
- TIFF header checks (repeated or unsorted tags) and the OpenCV pixel cap.

## 0.4.0

- Local vision-language model (Qwen3-VL-8B through `llama-server` on `127.0.0.1` with a
  per-run API key): schema-constrained answers, retries, a cache, and every retry and fallback
  reported.
- Tools `vlm_judge`, `vlm_series`, `vlm_edit`, `vlm_local` (SAM 2.1 masks), `vlm_crop` and the
  deterministic `adjust`.
- AI raw denoise in `basic` (`denoise = "nind"` or `"okeinla"`) with detail recovery and
  highlight protection; `nafnet` for RGB images.
- Model catalogue entries from archives (darktable-ai `.dtmodel`); a 60 MP cap for the AI
  denoise.
- The server cannot outlive nightlab (`PR_SET_PDEATHSIG`, pidfile); logs written without
  following symlinks; control characters escaped in logs.

## 0.3.1 (2026-12-06)

- `vignetting` option of `basic` (0-1, default 0.5): partial vignetting correction.

## 0.3.0 (2026-12-06)

- Judges `exposure`, `duplicates`, `eyes`, `aesthetic`; `blur` checks the largest face;
  `series` uses the camera's burst information through exiftool.
- Lens correction in `basic` (lensfun); `darktable` tool.
- `face_light`, `sky`, `lut`, `level`.
- `max_side`, WebP and AVIF export, metadata copy with exiftool, `rename = "date"` on import.
- Built-in model catalogue with pinned URLs and checksums; the `ai` extra.
- 120 MP pixel cap, bounded `.cube` parser, exiftool 12.38 or newer.

## 0.2.0 (2026-12-06)

- Judges and the plugin API for them; `blur` and `series` in the default pipeline.
- Reversible rejection into `_rejected/`.
- `report.json` with `last_run` and the current set of rejected photos; hints and `--no-hints`.
- Model downloads (`nightlab models`), offline mode, requirement checks before a run.

## 0.1.0 (2026-12-05)

- Folder-based, resumable pipeline with `run`, `clean` and `tools`; tools `link`, `copy`,
  `basic`, `clahe`, `jpeg` and the `copy` delivery.

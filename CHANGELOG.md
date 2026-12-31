# Changelog

## 0.9.0 (2026-12-31)

- **`nightlab compare` writes before/after sheets:** one JPEG per photo of a job (the camera's
  picture with its EXIF data next to the result with the corrections from `report.json`) and a
  static `index.html`, which also shows rejected photos with their reasons and lists photos without
  a result. It only reads the job; the sheets go to `OUT-compare` or `--dest DIR`.
- **`basic` corrects Sony lenses that lensfun does not know:** if lensfun has no camera, lens or
  calibration data for an ARW file, distortion and chromatic aberration are now corrected with the
  data the camera stored in the file for that shot (for example for the
  `E PZ 16-50mm F3.5-5.6 OSS II`); `lens_profile` in the report says so. Vignetting is not
  corrected in that case. Photos whose lens lensfun knows are developed as before.
- **`basic` keeps the detail of bright highlights:** a bright textured object in a darker scene (a
  white star on a Christmas tree, for example) no longer turns into a flat white shape: before the
  tone curve its detail is amplified and its level lowered. Smooth bright areas are not lowered,
  and large mid-tone and dark areas are unchanged.
- **The acceptance test set can be built from the repository:**
  `uv run python -m tests.acceptance.build_testset ROOT` downloads openly licensed photos, derives
  the rest and lays them out for `tests/acceptance`; `ATTRIBUTION.md` in the set names the authors
  and licences.
- **A `llama-server` without a usable GPU stops the run:** if the server started by nightlab
  warns that it found no usable GPU, the run now stops and names the likely causes, instead of
  answering on the CPU about 20 times slower. A machine without a usable GPU now needs
  `[vlm] gpu_layers = 0`. llama.cpp builds with the RPC backend do not print the warning, so they
  are not covered (see `docs/tools.md`).
- **A killed run keeps its rejection reasons:** `report.json` is now also written after each
  judge that rejected a photo, so after a power loss or SIGKILL the next run no longer lists
  those photos as `unknown (report lost)`.
- **`report.json` drops more outdated data of a photo processed again:** it now leaves the
  `groups` entry of an earlier run of that step; an entry that loses its best photo or is left
  with fewer than two members is dropped, and one whose key a new group takes moves to the key
  of its first remaining member. Passing through a `none` step counts as processing, so it also
  drops the photo's earlier hints, scores, applied data and group membership of that step.
- **`vlm_judge` keeps closed eyes when laughing or in a group photo:** closed eyes no longer
  reject a photo if the main person is laughing or 3 or more people are subjects of it. Such a
  photo is still subject to `reject_technical_below`, and if it is kept a hint says why. The
  model is now also asked for `laughing` and `people`; the prompt is version 4, so cached
  `vlm_judge` answers are asked again.

## 0.8.0 (2026-12-27)

- **`basic` keeps the hue of each colour through the tone curve:** the per-channel filmic curve
  turned hues, so skin drifted towards yellow (by about 4 degrees). The curve's lightness and
  chroma are now kept and the hue is taken from the linear input, so contrast and saturation
  stay as before. The LibRaw part of the yellow shift compared with the camera JPEG is not
  addressed.
- **`basic` exposes for faces:** when the YuNet model is installed, the automatic exposure of a RAW
  with faces is weighted towards them (up to 60 % in EV, less for small faces: the weight rises
  with the share of the frame the faces cover), so a face in front of a bright background is
  no longer left dark; a guard keeps the brightest 1 % of the frame from clipping because of it.
  Photos without faces, or without the model (one hint per run), are developed as before. `applied`
  records `face_weight` (the weight really used), `face_gain_ev` and, if it held the gain back,
  `face_gain_limited`.
- **`clahe` and the `sky` contrast no longer depend on Lab quantisation or image size:** CLAHE
  used a coarsely quantised Lab lightness and a clip limit that depended on the image size, so on
  smooth areas such as skies it was nearly a no-op and its strength varied with noise and
  resolution. It now uses a dense float lightness (the histogram is 8-bit, the change is added to
  the float value) and a size-independent clip limit. The options keep their scale: an internal
  factor of 0.65, calibrated on a set of real photos, makes the summed local-contrast gain at
  `amount = 0.5` match the old CLAHE's. Skies now get a visible effect (about 1.3x the old
  one, which barely touched them), and small pictures behave like large ones.

## 0.7.0 (2026-12-25)

- **Progress line in `nightlab run`:** one line on stderr shows the step, the photo n of N, the
  elapsed time and an estimate of the time left (on a terminal redrawn in place, otherwise a plain
  line every 30 seconds). In a step with judges the counter moves when photos leave the step, so
  during a long judge pass the line can stand still. A failed or rejected photo counts as done for
  its step, and the estimate counts every photo that still has to pass each later step.
- **Stable group records in `report.json`:** `series`, `vlm_series` and `duplicates` now name
  each group by its first member (the same members give the same key in every run) and report
  the members, the kept photos and the best one; `report.json` gets a persistent `groups`
  section built from that, merged across runs (see `docs/internals.md`). Which photos are kept
  or rejected does not change; the numeric `series_id` and `duplicate_group` scores stay.
- **`vlm_edit` can take back an earlier correction:** the prompt now says that every value is a
  change relative to the corrections applied so far (listed in each question) and that a negative
  value undoes part or all of an earlier one. The prompt is version 6, so cached `vlm_edit`
  answers are asked again.
- **`vlm_edit` no longer edits white balance:** the model is not asked for `temperature` and
  `tint` any more (they are removed from its schema, prompt and applied parameters); white
  balance comes from the camera and the develop step. Exposure, contrast, tone, saturation and
  vibrance are as before, and the skin guard still checks the colour edits. The options
  `max_temperature` and `max_tint` of `vlm_edit` are deprecated: they are still accepted but
  ignored, with one warning per run; remove them. The prompt is version 5, so
  cached `vlm_edit` answers are asked again. `adjust` keeps its `temperature` and `tint`.
- **Acceptance test on your own photo set:** `NIGHTLAB_TESTSET=/path uv run pytest
  tests/acceptance` checks the cull judges and the `level` estimate against expectations in a
  manifest (see `docs/internals.md`); skipped without the variable.
- **`vlm_local` skips an implausible sky:** a `sky` edit whose mask does not start in the top
  20 % of the picture, or whose centre of mass is in the lower half (a window low or in the
  middle of a wall, or a sky first visible below the top 20 %), is not applied and leaves the
  hint "vlm_local: sky skipped: mask not at the top of the frame". The check is geometric only:
  a window high on a wall can still pass. The other regions are unaffected.
- **`duplicates` keeps the better copy:** the best source wins before the scores (RAW over
  TIFF over JPEG, then a clearly larger resolution, at least 10 % more pixels); scores within
  5 % count as equal and then the larger file wins, so a downscaled or re-encoded copy no
  longer beats the original through artefact-boosted sharpness, and the file size never
  outranks the scores.
- **`blur` no longer calls a very dark photo blurry:** a photo whose preview is far too dark
  (mean luma below 8) or too bright (above 247) is still rejected when it fails the sharpness
  test, but with the reason "too dark to judge the sharpness (mean luma 4)" (or "too bright")
  instead of "blurry". Only the reason text changes; the limits are those of the `exposure`
  judge.
- **Model reasons are in English:** the prompts of `vlm_judge`, `vlm_series`, `vlm_edit`,
  `vlm_local` and `vlm_crop` now ask for the free text in English, and characters outside Latin
  script are removed from what the report stores. All five prompt versions went up, so cached
  answers of `vlm_judge`, `vlm_series`, `vlm_edit`, `vlm_local` and `vlm_crop` are asked again.
- **`vlm_judge` no longer asks for the photo's subject:** the field is gone from the answer
  (`last_run.applied` no longer has it) and the prompt is now version 2, so cached `vlm_judge`
  answers are asked again.
- **`vlm_edit` no longer gets a scene description from `vlm_judge`:** the tools no longer pass
  notes to each other (`notes-*.json` files in `vlm-cache` are no longer written; existing ones are ignored and removed by `nightlab clean`). Each tool's
  prompt now depends only on its own input. The `vlm_edit` prompt is now version 3, so cached
  `vlm_edit` answers are asked again.
- **Dry run and name clashes:** `--dry-run` now refuses input files whose names clash after
  `rename = "date"` or differ only in letter case, with the same message and exit code 1 as the
  real run. Before, it showed a normal plan when the new files clashed with each other, or when
  the input of a job that did not exist yet had such a clash.
- **Report of a resumed run:** `report.json` `last_run` no longer loses the `hints`, `scores` and
  `applied` data of photos a run does not process again (a resume for one photo used to erase
  the data of all the others). For every photo and step a run does process, what the previous
  report said about that pair is replaced completely, even when the new run reports nothing
  (no stale hints, scores or parameters). A new key `last_run.score_steps` records which step
  produced each score. If the previous `report.json` cannot be read, the run goes on with a
  warning and that data is lost; entries of it that do not fit are dropped with a warning.
- **`duplicates` twins:** a frame is rejected as `duplicate of <best>` only if it is within
  `hash_distance` of that best frame. Before, every frame within the distance of the first frame
  of the group was rejected, even when it was far from the best one. Such frames now form groups
  of their own.
- **`series` and `duplicates` ranking:** a `rank_by` score that only some photos of a group have
  no longer drops that key for the whole group. Photos without it rank below the others on that
  key, and the best photo gets a hint such as "eyes_open missing for S2, ranked last on it"
  (replacing "rank_by not used"). A key that no photo has is still ignored.
- **Rescan warnings in the report:** warnings logged while the run looks for new input files
  (a new file of a photo already in the job, a missing input folder, ...) are now also in
  `report.json` `last_run.warnings`; they used to appear only on the console and in the log.
- **Delivery with a different letter case:** a file in the output folder whose name differs
  from a photo's only in letter case (`img_1.jpg` for `IMG_1`) now counts as that photo's
  delivery, so the photo is not delivered again (and no "already exists ... not overwritten"
  warning repeats on every run). `clean` counts such a photo as delivered too. Nothing is
  overwritten.
- **Group judge failure:** an exception from `judge_group` is now one log line and one line in
  the error list (`judge X failed for N photos: ...`) instead of one per photo; the photos
  still stay at their position, are retried and are counted in `errors`.
- **Kind check through a manual cull:** a `"manual"` cull no longer hides a file kind that
  `export` or `deliver` cannot take, so a configuration such as `cull = "manual"`,
  `develop = "none"`, `export = "jpeg"` is now refused before the run, as it is without the
  manual cull. A manual step later in the pipeline still allows any kind.
- **`vlm_series` reasons:** a rejected shot of the main scene now carries the model's reason
  from the question it lost, not the reason the best shot won its last question with.
- **TIFF read-back:** every 16-bit TIFF the built-in tools write is read back once; if it does
  not decode, the tool runs once more, and a second failure fails the photo with `output TIFF
  unreadable after retry`.
- **TIFF with transparency:** an RGBA TIFF is now composited on white when its alpha channel
  is dropped (the transparent areas used to turn black).
- **Invalid ICC tag in a TIFF:** an ICC tag whose bytes are not an ICC profile (no `acsp`
  signature) is now ignored like other corrupt profiles, instead of being copied to the output.
- **AVIF without support:** a Pillow build that cannot write AVIF is now refused before the
  run, naming the command that checks it (with the Python that runs nightlab), instead of failing every photo at export.
- **`run.log` rotation:** `run.log` is rotated daily (`run.log.YYYY-MM-DD`) and rotated files
  older than 30 days are deleted at the start of a run, so the log no longer grows forever.
- **Documentation:** the plugin API is no longer called "stable" (it has no version number);
  archive (`.dtmodel`) models are not part of it. `report.json` is documented as internal.
  New notes on an external `[vlm] endpoint` (only `/health` is checked; changing the model
  behind it needs `nightlab clean`) and on trimming the server log (best effort).

## 0.6.0 (2026-12-23)

- **Lens correction in the report:** `lens_correction` in the `basic` develop report is now
  `true` only when a correction was really applied (it used to repeat the option, so it said
  `true` for an unknown lens). New optional keys: `lens_profile` (the lensfun profile used) and
  `lens_correction_reason` (why nothing was corrected).
- **`vlm_local` report:** every region now has `coverage`, the share of the image the mask
  used for the edit covers, and a region whose SAM mask was rejected also has `sam_coverage`,
  the share the rejected mask covered, so masks that cover nothing can be found in the report.
- **Durability:** `report.json` is flushed to disk before it replaces the previous one, so a
  power loss cannot leave an empty report. The model verification cache now also notices a
  model file that was replaced by another file of the same size and modification time.
- **`level` hint:** the hint names the rotation direction in words (`level: rotated 3.0
  degrees counter-clockwise (levelled)`) instead of a signed number in the opposite
  convention.
- **Step folder symlinked outside the job:** `run` (also `--dry-run`) now refuses
  a step folder that is a symlink or resolves outside the job, as `clean` already did,
  instead of working in the folder it points to.
- **Optional packages that fail to import:** when `onnxruntime` or `lensfunpy` is installed
  but cannot be imported (for example a missing system library), the error now says it could
  not be imported and shows the import error, instead of claiming it is not installed.
- **`duplicates` and `series`:** when a `rank_by` key is not used because some, but not all,
  photos of the group or moment have no such score, the best photo now gets a hint naming the
  key and the photos that lack it. Ranking is unchanged. `series` gives no hint when it keeps
  every photo of the moment.
- **`vlm_judge` boundary:** `reject_technical_below = N` now rejects only a technical score
  strictly below N; a score equal to N is kept (it used to be rejected), consistent with
  `judge_aesthetic`'s `reject_below`. With `reject_technical_below = 3`, photos scored 3 are now
  kept; raise N by one to keep the old behaviour. The default pipeline does not set the option.
- **`vlm_series` reasons:** the prompt (now version 3) tells the model not to refer to photos by
  number or position in its reason but to describe the difference. Cached `vlm_series` answers
  are not reused, so the model is asked again on the next run; other tools' caches are unchanged.
- **Tests:** a regression test checks that `vlm_local` masks land in the right place on photos
  larger than the working size; coverage is measured with branches and `pytest --cov` fails
  below 94 % (CI does not run it).
- **Documentation:** semantics of `none`, tool lists and configuration errors, per-photo versus
  run-level errors, `--config` on an existing job, the plugin runtime contract, what `clean`
  ends, install hints for external programs, the 60 MP limit of the AI denoise.
- **Missing job pipeline:** `nightlab run` on an existing job whose
  `OUT/.nightlab/pipeline.toml` is missing now stops with an error (exit code 1, also with
  `--dry-run`) and changes nothing, instead of silently running the job with the default
  pipeline and exit code 0. A job set up with a human gate (`cull = "manual"`) was thus
  processed automatically. Pass `--config FILE` or put the file back; with `--config` the run
  works as before and the copy is not recreated.
- **Tests:** process tests no longer fail now and then under load: a killed process that is
  not reaped yet (a zombie) counts as gone, and the check waits a few seconds.

## 0.5.0 (2026-12-15)

- **Input:** every run imports the photos added to the job's input folder since it last
  looked, and only those go through the pipeline. Photos already imported (delivered, rejected,
  removed or cleaned) are never imported again (`.nightlab/input.json`, kept by `clean`). Jobs
  of older versions learn their input folder from one run with `--input`. A new file for a
  photo already in the job is skipped with a warning. The `import` row counts the photos
  imported in the run.
- **Names that differ only in letter case** (`IMG_1.ARW` and `img_1.arw`) are refused, at job
  creation and for new input files, so a case-insensitive disk cannot mix two photos.
- **Input guard:** also compares the inode and the status change time, so a same-size rewrite
  of an input with its time restored is caught. `darktable` therefore works on a copy of the
  RAW instead of a hard link.
- **Restore:** a camera JPEG restored from `_rejected/` by copying (not only by moving) selects
  the RAW again. The README "redo" procedure is corrected for kept intermediate files.
- **Skin guard:** unchanged skin below the natural hue range (for example under red light) is
  accepted, and `vlm_local` scales down only the region edits that reach a face; edits
  elsewhere keep their full strength.
- **`vlm_series`:** a rejected shot names the best shot of its own scene and the reason given
  there.
- **Errors instead of tracebacks or false success:** a config file that is not UTF-8, a tool
  calling `sys.exit()` (the run now ends with exit code 1, not 0), non-string hints from a
  plugin, a symlinked input that disappears during a tool, a bare string from a plugin's
  requirements hook.
- **Robustness:** the ONNX layout check refuses built-in models with missing outputs or no
  input; a corrupt TIFF ICC tag is ignored; a grey RAW thumbnail gives a colour preview; faces
  in extreme aspect ratios; LUT files rewritten in place are reloaded; private files are written
  completely or not at all.
- **`series`:** a hint when the installed exiftool is too old to read burst information.
- **Docs:** the peak memory of the AI denoisers is about 65-110 bytes per pixel, not 40.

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

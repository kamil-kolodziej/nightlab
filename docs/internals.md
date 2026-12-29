# nightlab internals: storage, safety and security

Details behind the [README](../README.md) sections on storage, rejection, clean and security.

## Storage cleanup

- When a step has published a photo's new file, the older files of that photo that *nightlab
  itself wrote* into the step folders before it are deleted. Nightlab records what it writes
  (`OUT/.nightlab/published.json`: inode, size and modification time), and only a file that
  still matches its record is deleted. A file you placed, restored or saved over is never
  deleted, nor is anything in `01_import`, in `02_cull`, in a step set to `"manual"` or `"none"`,
  in `_rejected/`, any symlink (never followed), or an original. The highest folder that holds
  the photo still tells where it is. Files of jobs from older versions have no record and stay.
- Links of `none` steps (and of steps that passed a file on) that pointed to a file nightlab has
  just deleted are removed too (only those: a link you made by hand stays); so a photo whose
  latest file you delete is processed again from the earliest source that is left.
- When a photo is delivered, its remaining intermediate files that nightlab wrote in those step
  folders are deleted as well.
- `keep_intermediates = true` also turns the cleanup on delivery off, unless you set
  `clean_delivered = true` explicitly.
- TIFFs written by nightlab are compressed losslessly (Deflate with a horizontal predictor).
  Noisy photographic data compresses only by about 15-20 %, so most of the savings come from the two
  rules above. Compression costs a few seconds per 24 MP file.
- Before every step and before every output the free space of the job's disk is checked (and
  that of the output folder when it is on another disk). Room for the estimated size of the next
  output must be left on top of `min_free_gb`; otherwise the run stops with
  `not enough disk space: N GB free, need about M GB` and a partial report (`last_run.stopped`). A write that fails with "no space left on device" stops the run the same
  way instead of failing every remaining photo; if the partial report cannot be written either,
  that is only a warning and the disk-space message still comes first. Run again after freeing
  space. `import = "copy"` checks the room for the copies before it starts.

## Rejection

- A restore by *copy* leaves the files in `_rejected/` until `nightlab clean`; the photo
  counts as restored because it also has a file in the step folder.
- A file restored by copy counts like a link when its content is identical to the imported
  RAW or camera JPEG, so a copied camera JPEG still selects the RAW. A file with any other
  content (for example an edited JPEG) is used as it is.
- If `report.json` was lost, rejected photos are listed with the reason `unknown (report lost)`.

## Runs, interrupts and input files

- One run or clean at a time per job (`.nightlab/run.lock`); a second process exits with
  an error.
- `run.log` is a `logging.handlers.TimedRotatingFileHandler` (midnight, local time, rotated
  files named `run.log.YYYY-MM-DD`). The handler takes the day of an existing file from its
  modification time, so the first run of a new day rotates it although each run is a new
  process. The start of each run deletes rotated files dated more than 30 days ago (names
  that are not a date are left alone). New files get the permissions of your umask.
- `report.json` is internal: its layout may change between versions, so there is no table
  of its keys.
- A run keeps the `hints`, `scores` and `applied` data of the previous `report.json` for every
  photo and step it does not process: a resume for one photo leaves the others' data alone.
  For each (photo, step) pair the run does process, the previous data of that pair is replaced
  completely, also when the new run reports nothing. A `none` step processes the photos it
  passes on; a manual gate does not. A photo that is no longer in the job (its
  intermediates removed by `clean`, or delivered) is not processed, so it keeps its last data.
  If the previous `report.json` cannot be read, the run goes on with a warning and that data
  is lost (rejected photos then get the reason `unknown (report lost)`); entries of it that
  do not fit (wrong types, numbers that are not finite) are dropped with a warning. Group ids
  (`duplicate_group`, `series_id`) are numbered per run: they only mean something within the
  run that set them, so compare them only with the scores of the same run.
- `report.json` also has a top-level `groups` section for the groups of `series`, `vlm_series`
  and `duplicates` (absent until one was judged). Its keys are `"<kind>:<group key>"` (kind
  `series` or `duplicates`), where the group key is the name of the group's first member in name
  order at the time it was judged. Each entry has `kind`, `step`,
  `tool`, `members` and `kept` (names in name order), `best` (the best of the group; for a
  `vlm_series` series with several scenes, that of the scene of the first member), `reasons`
  (the rejection reason of each rejected member) and `run_started` (the `started` of the run
  that judged it). `kept` means kept by this judge: a later judge or step may still reject a
  member, so check `rejected` or the photo's own verdict. If two judges of a run produce the
  same key, the later one replaces the entry. The judges report `group_key`, `group_kind`,
  `members`, `kept` and `best` per photo in their details; under `applied` only `group_key`,
  `group_kind` and `best` are repeated, the lists are in `groups` alone. A photo a run
  processes again in the step of an earlier entry leaves that entry: its name is removed from
  `members` and `kept`, and its reason from `reasons`. An entry that loses its `best` this way,
  or is left with fewer than two members, is dropped. An entry keeps its key when members
  leave, unless a group of the new run takes that key: then the older entry moves to the key of
  its first remaining member (`group_key` under `applied` is not rewritten), and is replaced if
  that key is the same or taken. All other entries are kept, also those whose photos are gone
  (cleaned or delivered). An entry that does not fit is dropped with a warning, like the other
  data of the previous report.
- Ctrl+C or SIGTERM stops cleanly (exit 130 / 143), removes temporary files and writes a
  partial `report.json` with `"interrupted": true` (the list of rejected photos is kept).
  Leftovers of killed runs are swept at the start of the next run.
- A hard stop (power loss, SIGKILL, the OOM killer) leaves no chance to write anything at the
  end, so the report is also written during the run: after each judge of a step that rejected a
  photo, marked `"interrupted": true`. The next run lists those photos with their reasons. A
  stop while the rejections of a judge are being linked into `_rejected/`, or a power loss
  within seconds of that write, can still leave them `unknown (report lost)`. A failure to
  write the report at that point is a warning and the run goes on.
- Deleting an original (or a file or link in a step folder) while a tool is working on it is
  reported for that photo as `source file disappeared during processing`. A file whose size,
  modification time, inode or status change time (ctime) changed counts as "modified its
  input": this also catches a rewrite of the same size whose modification time was set back,
  and a replacement by another file. Another program that changes only the metadata of a
  source file during the tool call (permissions, a new hard link, extended attributes) causes
  the same error; the photo is tried again on the next run.
- Every 16-bit TIFF written by `write_tiff16` (all built-in tools except
  the `darktable` develop tool, whose file comes from an external program) is read back once, which costs one
  extra decode per TIFF. If it does not decode, the tool raises `CorruptOutputError`; the
  step then runs that tool once more with a fresh context and an emptied `out_dir`, and a
  second failure fails the photo with `output TIFF unreadable after retry`. JPEG outputs are
  not read back.
- The job keeps its input folder and the names of the input files it has handled in
  `OUT/.nightlab/input.json`. Every run lists the top level of that folder and imports the
  supported files whose names are not listed, with the job's import tool and its `rename`
  option. The new photos then go through all steps. `clean` keeps the list, so a cleaned job
  does not import its old photos again.
- A file is known by its name only. A file changed after import is not imported again: with
  `link` the job sees the new content if the photo has not been processed yet, and with `copy`
  the job keeps its copy. A file deleted from the input leaves the job as it is, and a name
  that comes back is not imported again (rename the file to import it as a new photo).
- A new file of a photo already in the job (same stem, for example the RAW of a delivered
  JPEG) is not imported; a warning names it once.
- A new file whose stem differs only in letter case from a file the job already has
  (`img_1.ARW` after `IMG_1.JPG`) stops the run before anything is imported, as at creation;
  a dry run stops too. The input names are compared, also with `rename = "date"`.
- New files of the same kind for one photo (`A.ARW` and `A.DNG`) stop the run, as at creation.
  A failed or interrupted import removes what it created and is retried by the next run.
  `import = "copy"` checks the room for the new copies first.
- `--input` on an existing job may repeat the job's folder; another folder is ignored with a
  warning that names the job's folder. A damaged `input.json` is a warning and nothing is
  imported until you fix or delete it.
- If the input folder is missing (an unmounted disk, a removed card), the run warns and goes on
  with the photos already in the job. If it is the output folder itself, no new photos are
  imported.
- Jobs created by nightlab 0.4.1 or earlier do not know their input folder: run them once with
  `--input IN`. The files already in IN then count as imported, and only files added
  afterwards are imported. Deleting a damaged `input.json` has the same effect.
- A dry run lists the new photos (the `new` column of every step) and writes nothing. The
  `import` row's `new` is the number of photos imported in this run.
- Photos added later are culled among themselves: burst and duplicate judges compare only the
  photos that reach the step in the same run.
- A full disk stops the run (see [Storage cleanup](#storage-cleanup)).
- TIFF headers are checked before decoding: a header with a repeated tag, tags out of order, or
  other than 1, 3 or 4 samples per pixel is refused, the size is cross-checked with Pillow, and
  the decoder's own pixel limit (OpenCV) is set to the same 120 MP cap.

## Clean

`nightlab clean --output OUT` empties all step folders and removes the model answer cache
`vlm-cache/` (keeps the folders, `pipeline.toml`, `report.json`, `run.log`, `input.json` and the
delivered photos). It never follows symlinks, never touches the input folder and never touches anything outside `OUT/.nightlab/0X_*`. It asks for
confirmation (or requires `--yes` without a terminal) when photos are waiting at a gate,
`01_import` contains real files rather than links, or any step folder (including
`_rejected/`) holds real files of photos that have not been delivered yet (hand-edited
files and materialised copies may be your only copy of an edit).

`run` (also `--dry-run`) and `clean` refuse a step folder that is a symlink or
resolves outside the job, with an error naming the folder; a missing step folder is recreated
with a warning.

## Model downloads

Only HTTPS (also after redirects), a size limit of 1.1 times the pinned size, a pinned SHA-256
that is verified, an atomic rename into the cache and a lock against concurrent downloads. A
model that fails verification is deleted. Archive entries (`.dtmodel`, a zip) are verified as a
whole, the needed members are extracted and each is verified against its own SHA-256; entries
with unsafe paths are refused. The cache folder is created with mode `0700`.

## Other hardening

- Images with more than 120 megapixels (`nightlab.limits.MAX_PIXELS`) are refused
  before they are decoded (TIFFs with samples wider than 16 bit too), and decompression-bomb
  warnings of Pillow are errors.
- A tool or judge that changes a file it was given (for example through a symlink to an
  original) fails the photo with "modified its input".
- Control characters in file names, reasons and messages are escaped on the console;
  `report.json` keeps the raw values. Stale temporary files are swept by exact name pattern only.
- RAW decoding uses LibRaw through `rawpy`, a native library that parses complex files.
  Keep dependencies updated (`uv lock --upgrade`).
- Delivered files and `report.json` are created with the normal permissions of your
  umask (`0666 & ~umask`), so other users and services can read them as expected.

## Acceptance test on a photo set

`tests/acceptance` checks the cull judges and the `level` estimate against a set of photos.
`uv run python -m tests.acceptance.build_testset ROOT` builds the shipped set (about 0.9 GB): it
downloads the openly licensed photos of `tests/acceptance/testset-manifest.toml` one at a time (20 s
apart), derives the rest (blur, exposure, crop, rotation, ...), links them by stage into
`ROOT/sets/<stage>/` and writes `ROOT/ATTRIBUTION.md`; photos are never committed. A busy server
is waited for as long as it asks; after a request to wait more than 15 minutes, or a third refusal
in a row, its host gets no more requests in that run. A failed download leaves out that photo and
what is derived from it (exit 1), and running it again fetches only what is missing.
`--manifest FILE` builds a set of your own, with the fields described at the top of the shipped
manifest. `tests/acceptance/pipeline-light.toml` is a CPU-only config for a full run on the set
(needs `uv sync --extra ai`).

Set `NIGHTLAB_TESTSET` to `ROOT`, or to any folder with `input/` (all photos, flat) and
`testset-manifest.toml`; the test is skipped otherwise. Developing `raw-16` of
the shipped set (61 MP) takes more than 4 GB of memory; with less, leave it out:
`--deselect 'tests/acceptance/test_acceptance.py::test_level[raw-16]'`.

Every `[[photo]]` entry has an `id` (the file name stem) and may add
`keep` (bool; `false` means a judge must reject it), `reject_tool` (with `keep = false`: the judge
that must reject it, such as `blur`, `exposure`, `eyes` or `duplicates`), `level_deg` (the
rotation `level` should apply, counter-clockwise positive, `0` = leave alone) with `level_tol`
(default 0.5), `known_issue` (an issue number) with `known_issue_check` (`cull`, `level` or
`report`; default `level` if the entry has `level_deg`, else `cull`): only that check is then an
expected failure (`cull` also covers the report check of that photo; needs `known_issue`); and `input = false` for entries without a file. `reject_tool` must name a
cull judge. The judges run in pipeline order on the same previews
as a run, with the default pipeline's options (`blur` and the judges the manifest names, `series` only if named;
`eyes` only with its models, VLM judges never); `level` gets what it gets in the default pipeline: a RAW's `basic`
develop output, then `clahe`. With `NIGHTLAB_TESTSET_REPORT` pointing to the `report.json` of a full run on the set,
the `keep`/`reject_tool` expectations are also checked against it. A failure is one line per
photo: id, expected, got, scores.

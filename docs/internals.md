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
- If `report.json` was lost, rejected photos are listed with the reason `unknown (report lost)`.

## Runs, interrupts and input files

- One run or clean at a time per job (`.nightlab/run.lock`); a second process exits with
  an error.
- Ctrl+C or SIGTERM stops cleanly (exit 130 / 143), removes temporary files and writes a
  partial `report.json` with `"interrupted": true` (the list of rejected photos is kept).
  Leftovers of killed runs are swept at the start of the next run.
- Deleting an original while a tool is working on it is reported for that photo as
  `source file disappeared during processing`; only a changed size or time of an existing file
  counts as "modified its input".
- A full disk stops the run (see [Storage cleanup](#storage-cleanup)).
- A run that continues an earlier one does not lose its data: the `applied`, the `scores` and
  the `hints` of the earlier runs are taken over into the new `last_run`. The data of a tool
  that ran again replaces the older data of that tool, and the hints of a photo and a step are
  replaced too. The rejected photos were already carried over from the beginning. If
  `report.json` cannot be read, the run goes on with a warning, but the data of the earlier
  runs is then lost.
- TIFF headers are checked before decoding: a header with a repeated tag, tags out of order, or
  other than 1, 3 or 4 samples per pixel is refused, the size is cross-checked with Pillow, and
  the decoder's own pixel limit (OpenCV) is set to the same 120 MP cap.
- Every file nightlab writes is read back right after writing it: a file that cannot be
  decoded (a broken strip, a half written file) is written again, up to three times, and the
  tool that wrote it is run once more. A file that stays broken fails its photo with a clear
  message; the run goes on with the other photos and the photo is processed again in the next
  run.

## Clean

`nightlab clean --output OUT` empties all step folders and removes the model answer cache
`vlm-cache/` (keeps the folders, `pipeline.toml`, `report.json`, `run.log` and the delivered
photos). It never follows symlinks, never touches the input folder and never touches anything outside `OUT/.nightlab/0X_*`. It asks for
confirmation (or requires `--yes` without a terminal) when photos are waiting at a gate,
`01_import` contains real files rather than links, or any step folder (including
`_rejected/`) holds real files of photos that have not been delivered yet (hand-edited
files and materialised copies may be your only copy of an edit).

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

# CLAUDE.md

nightlab is a Python CLI that runs a folder of photos (camera RAW, TIFF, JPEG) through a fixed,
configurable post-processing pipeline and delivers finished files into an output folder. A
job's state is the files in its step folders, so runs are resumable and idempotent.
Behaviour: [README.md](README.md); storage, safety, run semantics:
[docs/internals.md](docs/internals.md); tools and options: [docs/tools.md](docs/tools.md);
plugin API: [docs/plugins.md](docs/plugins.md).

## Layout

- `src/nightlab/`: `cli.py` (entry point `main`), `engine.py` (runs steps 2-9 over a job),
  `batch.py` (tools and judges of one step), `config.py` (pipeline TOML), `job.py` (creation,
  import of new input files, lock), `clean.py` (`clean`, its confirmation check, sweep of stale
  temporary entries), `compare.py` (`compare`: data, destination rules, index page),
  `compare_text.py` (panel lines), `compare_sheet.py` (drawing), `steps.py`, `kinds.py`, `registry.py`,
  `models.py` (pinned model catalogue, downloads), `requirements.py`, `storage.py`,
  `published.py`, `progress.py` (progress line), `report.py`, `limits.py`; `plugin.py` is the public
  plugin API.
- `src/nightlab/tools/`: built-in tools, `base.py` (protocols, `ToolContext`, `Verdict`) and
  shared helpers (`imageio.py`, `external.py`, ...).
- `src/nightlab/vlm/`: local vision-language model client, server, cache, `prompt_files/`.
- `src/nightlab/default_pipeline.toml`: the built-in pipeline (package data).
- `examples/pipeline-vlm.toml`: the heavy VLM pipeline (not in the installed package).
- `tests/unit/`; `tests/integration/` and `tests/acceptance/` (optional, real photos); fakes and helpers in `tests/*.py`.

## Commands

[uv](https://docs.astral.sh/uv/), Python 3.11+ (CI: 3.11 and 3.12), POSIX only.

```bash
uv sync                                    # dev environment; --extra ai adds onnxruntime
uv run pytest                              # all tests: no real photos, models or programs
uv run pytest tests/unit/test_config.py::test_missing_import_is_error   # one test
scripts/check.sh                           # what CI checks: ruff check, ruff format, mypy, pytest; don't pipe it
uv run nightlab tools                      # installed tools (also: python -m nightlab)
uv run nightlab run --input IN --output OUT [--config FILE] [--dry-run]
NIGHTLAB_TEST_RAW_DIR=/path/to/raws uv run pytest tests/integration   # optional
uv run python -m tests.acceptance.build_testset /path                 # download and derive the test set (network)
NIGHTLAB_TESTSET=/path uv run pytest tests/acceptance                 # optional, that set or your own
```

CI (`.github/workflows/ci.yml`) runs `uv sync --locked`, `scripts/check.sh`, and
`nightlab tools` from a freshly built wheel. Ruff line length 100; mypy `strict` on `src` only.

## Architecture and invariants

- **Steps** are fixed in `steps.py`: `import, cull, develop, local, style, retouch, crop,
  export, deliver`, folders `.nightlab/01_import` ... `08_export`; `deliver` writes to the
  output root. A photo is its file name stem; its working file follows `KIND_PRIORITY`
  (raw > tiff > jpeg); the highest step folder holding it is its position.
- **Tools come only from entry points** (`nightlab.tools` in `pyproject.toml`), looked up by
  `(step, name)`; the steps come from the tool's `steps` attribute, not the entry point name.
  A new built-in tool needs an entry point, a re-sync (`uv sync`) before the registry sees it,
  a row in the README tool table and a section in `docs/tools.md`.
- **Tool contract** (`tools/base.py`): `run()` never modifies `input_path` and returns a new
  regular file of a supported kind directly inside `out_dir`. `batch.py` snapshots the input
  and source files (size, mtime, inode, ctime) around every call and fails the photo with
  "modified its input" otherwise. Judges never write images; a rejecting `Verdict` needs a
  reason; scores must be finite; `add_applied` data must be JSON-serialisable.
- **Judges:** `group = False` with `judge()`, or `group = True` with `judge_group()` returning
  a verdict for every stem; a mismatch is not registered. In a step, tools up to the last
  judge run position by position across all photos; later tools run photo by photo.
- **Errors:** any exception from a tool (preferably `PhotoError`) fails only that photo; it
  stays in place, others continue, the run exits 1. `SystemExit` from a tool is exit 1, never
  success. Exit codes: 0 ok, 1 error, 2 usage, 130/143 interrupted.
- **Configuration:** `config.resolve_config_path`: `--config`, else the job's snapshot
  `OUT/.nightlab/pipeline.toml`, else the built-in default only when no job exists. A missing
  snapshot of an existing job is a `ConfigError`, never a silent fallback. A step left out is
  `"none"`; `import` is required; `deliver` must be a tool; `"manual"`/`"none"` cannot be in a
  list. `[options.<tool name>]` is shared by every step that uses that name.
- **Option validation:** `validate_options()` rejects unknown keys with
  `check_unknown_options()`. Shared option tables are merged by matching messages that start
  with `unknown option '<key>'`, so keep that wording.
- **Kinds:** validation simulates a RAW through the steps but checks only `export` and
  `deliver` strictly; elsewhere a tool that does not accept the arriving kind is skipped at
  run time with a warning.
- **Files:** write to a temp file and `os.replace`. Temp names must match the sweep patterns
  in `clean.py` (`.tmp-*`, `.report-*`, ...), which remove leftovers by exact name only.
  Intermediate cleanup deletes only files that still match their `published.json` record,
  never links, originals, `01_import`/`02_cull` or user-placed files. User-facing files are
  created with `umask_mode()`.
- **External programs** go through `tools/external.run_program` (argument list, no shell,
  timeout, process group killed); `vlm/server.py` is the only other `Popen`. Pass absolute
  paths. exiftool older than 12.38 is never run.
- **Images** are decoded through the checks in `tools/imageio.py` and `preview.py` (120 MP cap,
  `limits.MAX_PIXELS`). `limits.py` is imported first by the package and must not import cv2.
- **VLM determinism:** temperature 0, fixed seed; answers cached by preview content, prompt
  id and version, model and schema. Each prompt file starts with `version: N`: raise it when
  the prompt changes and update the version list in the README (`test_vlm_prompts.py` checks).
- Console output escapes control characters (`report.escape_control`); `report.json` keeps
  raw values.

## Pitfalls

- `onnxruntime` is the optional `ai` extra: import it lazily (as in `onnx_runtime.py`) and
  declare `requires_packages = ("onnxruntime",)`. Tests run without it (fake sessions). Do
  not add `mediapipe` or another OpenCV variant (a test forbids it).
- `darktable-cli`, `exiftool`, `llama-server` are optional; tests use fake scripts from
  `tests/fake_programs.py`, and download tests use fake HTTP responses.
- `tests/conftest.py` (autouse) clears `NIGHTLAB_*`/`XDG_*` variables, uses an empty per-test
  model cache, fakes free disk space and an empty lensfun database, and resets process-wide
  caches: a new module-level cache needs its reset there.
- `tests/helpers.write_config()` keeps intermediate files unless `extra` has `[storage]`.
  CLI tests call `nightlab.cli.main([...])` in process.
- Skipped without the right environment: the integration test, the AVIF test (Pillow without
  AVIF), letter-case tests on case-insensitive filesystems.
- Never commit photos (`.gitignore` blocks RAW/JPEG/TIFF); tests generate images at runtime.
  Example configs must not contain personal paths (a test checks `/home/` and `/Users/`).
- `CHANGELOG.md` collects user-visible changes under "Unreleased".

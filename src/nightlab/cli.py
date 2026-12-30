"""Command-line interface."""

import argparse
import contextlib
import glob
import logging
import logging.handlers
import os
import signal
import sys
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from types import FrameType
from typing import Any

from nightlab import __version__
from nightlab.clean import clean_job, needs_confirmation, sweep_stale
from nightlab.compare import INDEX, CompareError, collect, summary, write_comparison
from nightlab.config import (
    ConfigError,
    PipelineConfig,
    load_config,
    resolve_config_path,
    validate,
)
from nightlab.engine import collect_warnings, run
from nightlab.job import (
    Job,
    JobError,
    check_import_input,
    check_import_names,
    create_job,
    import_new_photos,
    job_exists,
    job_lock,
    open_job,
)
from nightlab.models import (
    ModelError,
    ModelSpec,
    ensure_model,
    is_cached,
    is_offline,
    load_catalogue,
)
from nightlab.photos import scan_folder, supported_files
from nightlab.progress import Progress
from nightlab.registry import Registry
from nightlab.report import RunReport, escape_control
from nightlab.requirements import check_requirements, required_models
from nightlab.storage import DiskSpaceError
from nightlab.vlm import VlmError

log = logging.getLogger("nightlab")

#: Rotated `run.log.YYYY-MM-DD` files older than this many days are deleted.
RUN_LOG_KEEP_DAYS = 30


def _absolute(text: str) -> Path:
    """A path argument as an absolute path (never relative, never mistaken for an option)."""
    return Path(os.path.abspath(text))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nightlab",
        description="Automatic, resumable photo post-processing driven by plain folders.",
    )
    parser.add_argument("--version", action="version", version=f"nightlab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="create a job (first run) and reconcile all steps")
    run_p.add_argument(
        "--output", "-o", type=_absolute, required=True, help="output folder (the job)"
    )
    run_p.add_argument(
        "--input",
        "-i",
        type=_absolute,
        help="input folder (needed at job creation; every run imports the photos added to it)",
    )
    run_p.add_argument(
        "--config", "-c", type=_absolute, help="pipeline.toml (default: job or built-in)"
    )
    run_p.add_argument(
        "--dry-run", action="store_true", help="show what would be done, write nothing"
    )
    run_p.add_argument(
        "--no-hints", action="store_true", help="do not print hints (they are still stored)"
    )
    run_p.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    clean_p = sub.add_parser("clean", help="empty all step folders of a job")
    clean_p.add_argument("--output", "-o", type=_absolute, required=True)
    clean_p.add_argument("--yes", "-y", action="store_true", help="do not ask for confirmation")
    clean_p.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    compare_p = sub.add_parser("compare", help="write before/after sheets of a job's photos")
    compare_p.add_argument("--output", "-o", type=_absolute, required=True, help="the job")
    compare_p.add_argument(
        "--dest", "-d", type=_absolute, help="folder for the sheets (default: <OUT>-compare)"
    )
    compare_p.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    sub.add_parser("tools", help="list installed tools")

    models_p = sub.add_parser("models", help="list and download the models tools may need")
    models_sub = models_p.add_subparsers(dest="models_command", required=True)
    models_sub.add_parser("list", help="list known models and whether they are downloaded")
    download_p = models_sub.add_parser(
        "download", help="download models (default: those the config needs)"
    )
    download_p.add_argument("names", nargs="*", metavar="NAME", help="models to download")
    download_p.add_argument("--all", action="store_true", help="download every known model")
    download_p.add_argument(
        "--config",
        "-c",
        type=_absolute,
        help="pipeline.toml whose models to download (default: built-in)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "tools":
        return _cmd_tools()
    if args.command == "models":
        return _cmd_models(args)
    progress = Progress(sys.stderr) if args.command == "run" and not args.dry_run else None
    handlers = _setup_logging(getattr(args, "verbose", False), progress)
    previous_handler = _install_sigterm()
    try:
        if args.command == "run":
            return _cmd_run(args, handlers, progress)
        if args.command == "compare":
            return _cmd_compare(args)
        return _cmd_clean(args)
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130
    except _Terminated as exc:  # SIGTERM (143); temp dirs were cleaned while unwinding
        print("error: terminated", file=sys.stderr)
        return exc.code if isinstance(exc.code, int) else 1
    except SystemExit as exc:  # sys.exit() in a tool, plugin or library: never a success
        return _fail(f"the run was stopped by an unexpected exit (code {exc.code!r})")
    except (OSError, VlmError, DiskSpaceError) as exc:
        return _fail(str(exc))
    finally:
        _restore_sigterm(previous_handler)
        _teardown_logging(handlers)


class _Terminated(SystemExit):
    """Raised by the SIGTERM handler (a plain SystemExit may come from a plugin)."""


def _install_sigterm() -> Any:
    def handler(signum: int, frame: FrameType | None) -> None:
        raise _Terminated(128 + signum)

    try:
        return signal.signal(signal.SIGTERM, handler)
    except ValueError:  # not in the main thread
        return None


def _restore_sigterm(previous: Any) -> None:
    if previous is not None:
        signal.signal(signal.SIGTERM, previous)


# ------------------------------------------------------------------------ logging
class _SafeFormatter(logging.Formatter):
    """Console formatter that neutralises control characters (terminal escape injection)."""

    def __init__(self, fmt: str, escape_newlines: bool = False) -> None:
        super().__init__(fmt)
        self._keep_newlines = not escape_newlines

    def format(self, record: logging.LogRecord) -> str:
        return escape_control(super().format(record), keep_newlines=self._keep_newlines)


class _ConsoleHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """Writes log lines to stderr without breaking the progress line."""

    def __init__(self, progress: Progress | None) -> None:
        super().__init__(sys.stderr)
        self._progress = progress

    def emit(self, record: logging.LogRecord) -> None:
        if self._progress is None:
            super().emit(record)
            return
        self._progress.clear()
        try:
            super().emit(record)
        finally:
            self._progress.redraw()


def _setup_logging(verbose: bool, progress: Progress | None = None) -> list[logging.Handler]:
    console = _ConsoleHandler(progress)
    console.setLevel(logging.DEBUG if verbose else logging.WARNING)
    console.setFormatter(_SafeFormatter("%(levelname)s: %(message)s"))
    log.setLevel(logging.DEBUG)
    log.addHandler(console)
    return [console]


def _delete_old_run_logs(log_path: Path) -> None:
    """Delete rotated logs (`run.log.YYYY-MM-DD`) older than `RUN_LOG_KEEP_DAYS`; other names
    and `run.log` itself are never touched."""
    oldest = date.today() - timedelta(days=RUN_LOG_KEEP_DAYS)
    for path in log_path.parent.glob(glob.escape(log_path.name) + ".*"):
        try:
            day = datetime.strptime(path.name[len(log_path.name) + 1 :], "%Y-%m-%d").date()
        except ValueError:
            continue
        if day < oldest:
            with contextlib.suppress(OSError):
                path.unlink()


def _attach_log_file(job: Job, handlers: list[logging.Handler], verbose: bool) -> None:
    _delete_old_run_logs(job.log_path)
    # The handler works out from the file's modification time whether the log belongs to an
    # earlier day, so it rotates across separate runs too (each run is a new process).
    file_handler = logging.handlers.TimedRotatingFileHandler(
        job.log_path, when="midnight", encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    file_handler.setFormatter(
        _SafeFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s", escape_newlines=True)
    )
    log.addHandler(file_handler)
    handlers.append(file_handler)


def _teardown_logging(handlers: list[logging.Handler]) -> None:
    for handler in handlers:
        log.removeHandler(handler)
        handler.close()


def _fail(message: str) -> int:
    print(f"error: {escape_control(message, keep_newlines=True)}", file=sys.stderr)
    return 1


# --------------------------------------------------------------------------- run
def _load_and_validate(
    config_path: Path, registry: Registry
) -> tuple[PipelineConfig, list[str]] | None:
    try:
        config = load_config(config_path)
        warnings = validate(config, registry)
    except ConfigError as exc:
        print(f"error: invalid configuration ({config_path}):", file=sys.stderr)
        for problem in exc.problems:
            print(f"  - {problem}", file=sys.stderr)
        return None
    return config, warnings


def _cmd_run(
    args: argparse.Namespace, handlers: list[logging.Handler], progress: Progress | None
) -> int:
    output: Path = args.output
    registry = Registry.from_entry_points()
    exists = job_exists(output)
    snapshot = output / ".nightlab" / "pipeline.toml" if exists else None
    try:
        config_path = resolve_config_path(args.config, snapshot)
    except ConfigError as exc:
        return _fail(str(exc))
    loaded = _load_and_validate(config_path, registry)
    if loaded is None:
        return 1
    config, warnings = loaded
    for warning in warnings:
        log.warning("%s", warning)
    if not _prepare_requirements(config, registry, args.dry_run):
        return 1

    try:
        if args.dry_run:
            report = _dry_run(args, config, registry, exists)
        else:
            job = _prepare_job(args, config, config_path, registry, exists)
            with job_lock(job):
                sweep_stale(job)
                _attach_log_file(job, handlers, args.verbose)
                log.info("run started (output %s, config %s)", output, config_path)
                rescan_warnings: list[str] = []
                with collect_warnings(rescan_warnings):
                    imported = _import(job, args, config, registry, exists)
                report = run(
                    job,
                    config,
                    registry,
                    imported=imported,
                    earlier_warnings=rescan_warnings,
                    progress=progress,
                )
                log.info("run finished: %d error(s)", report.error_count)
    except JobError as exc:
        return _fail(str(exc))

    _print_report(report, show_hints=not args.no_hints)
    return 0 if report.ok else 1


def _prepare_requirements(config: PipelineConfig, registry: Registry, dry_run: bool) -> bool:
    """Check packages, programs and models of the used tools; download missing models.

    Returns False (after printing the reasons) if the run must not start. A dry run only
    reports what would be downloaded.
    """
    result = check_requirements(config, registry, load_catalogue())
    if result.errors:
        print("error: the tools of this configuration cannot run here:", file=sys.stderr)
        for problem in result.errors:
            print(f"  - {problem}", file=sys.stderr)
        return False
    if dry_run:
        for spec in result.missing_models:
            print(f"would download model {spec.name} ({_megabytes(spec.size)})")
        return True
    try:
        for spec in result.missing_models:
            print(f"downloading model {spec.name} ({_megabytes(spec.size)}) ...", file=sys.stderr)
            ensure_model(spec)
    except ModelError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return False
    return True


def _megabytes(size: int) -> str:
    return f"{size / 1_000_000:.1f} MB"


def _prepare_job(
    args: argparse.Namespace,
    config: PipelineConfig,
    config_path: Path,
    registry: Registry,
    exists: bool,
) -> Job:
    if exists:
        return open_job(args.output)
    return create_job(args.output, args.input, config_path, config, registry)


def _import(
    job: Job, args: argparse.Namespace, config: PipelineConfig, registry: Registry, exists: bool
) -> int | None:
    """Import the photos added to the input of an existing job; the number of photos imported
    in this run (None if the import step reads no input folder)."""
    if exists:
        stems = import_new_photos(job, args.input, config, registry)
        return None if stems is None else len(stems)
    tools = config.steps["import"].tools
    tool = registry.get("import", tools[0]) if tools else None
    if tool is None or not tool.needs_input:
        return None
    return len(scan_folder(job.step_dir("import")))


def _dry_run(
    args: argparse.Namespace, config: PipelineConfig, registry: Registry, exists: bool
) -> RunReport:
    if exists:
        job = open_job(args.output)
        stems = import_new_photos(job, args.input, config, registry, dry_run=True)
        new = {stem: 1 for stem in stems or ()}
        count = None if stems is None else len(stems)
        return run(job, config, registry, dry_run=True, initial_positions=new, imported=count)
    tools = config.steps["import"].tools
    name = tools[0] if tools else None
    tool = registry.get("import", name) if name else None
    check_import_input(tool, name, args.input)
    seeds: dict[str, int] = {}
    imported = None
    if tool is not None and tool.needs_input:
        files = supported_files(args.input)
        check_import_names(tool, name, files, config)
        seeds = {stem: 1 for stem in {p.stem for p in files}}
        imported = len(seeds)
    return run(
        Job(args.output), config, registry, dry_run=True, initial_positions=seeds, imported=imported
    )


def _print_report(report: RunReport, show_hints: bool = True) -> None:
    if report.dry_run:
        print("dry run: nothing was written")
    print(report.render(show_hints))
    if report.problems:
        print("\n" + report.render_problems())


# ----------------------------------------------------------------------- compare
def _cmd_compare(args: argparse.Namespace) -> int:
    output: Path = args.output
    dest: Path = args.dest or output.parent / f"{output.name}-compare"

    def on_sheet(number: int, total: int, name: str, problems: list[str]) -> None:
        print(f"[{number}/{total}] {escape_control(name)}", flush=True)
        for problem in problems:
            stem = Path(name).stem
            print(f"error: {escape_control(f'{stem}: {problem}')}", file=sys.stderr, flush=True)

    try:
        comparison = collect(Job(output))
        complete = write_comparison(comparison, dest, on_sheet)
    except (CompareError, JobError) as exc:
        return _fail(str(exc))
    print(summary(comparison))
    print(escape_control(str(dest / INDEX)))
    return 0 if complete else 1


# ------------------------------------------------------------------------- clean
def _cmd_clean(args: argparse.Namespace) -> int:
    try:
        job = open_job(args.output)
        registry = Registry.from_entry_points()
        config = _config_for_clean(job, registry)
        with job_lock(job):
            reasons = needs_confirmation(job, config, registry)
            confirm = _ask if sys.stdin.isatty() else None
            removed = clean_job(job, reasons, args.yes, confirm)
    except JobError as exc:  # includes CleanAborted
        return _fail(str(exc))
    print(f"cleaned: removed {removed} entr{'y' if removed == 1 else 'ies'} from step folders")
    return 0


def _config_for_clean(job: Job, registry: Registry) -> PipelineConfig | None:
    """The job's config, or None (with a warning) if it no longer loads or validates."""
    try:
        config = load_config(job.config_path)
        validate(config, registry)
    except ConfigError as exc:
        log.warning(
            "pipeline.toml cannot be used (%s); the number of waiting photos is unavailable, "
            "only the check for regular files in 01_import is done",
            "; ".join(exc.problems),
        )
        return None
    return config


def _ask(reasons: list[str]) -> bool:
    print("This will empty all step folders. Please note:")
    for reason in reasons:
        print(f"  - {reason}")
    answer = input("Proceed? [y/N] ")
    return answer.strip().lower() in ("y", "yes")


# ------------------------------------------------------------------------- tools
def _cmd_tools() -> int:
    registry = Registry.from_entry_points()
    rows = [("tool", "type", "steps", "accepts", "produces", "group")]
    for info in registry.all():
        rows.append(
            (
                info.name,
                info.tool_type,
                ",".join(info.steps),
                ",".join(info.accepts) or "-",
                info.produces or ("same" if info.accepts else "-"),
                ("yes" if info.group else "no") if info.tool_type == "judge" else "-",
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print(
            "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        )
    for warning in registry.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


# ------------------------------------------------------------------------ models
def _cmd_models(args: argparse.Namespace) -> int:
    warnings: list[str] = []
    catalogue = load_catalogue(warnings)
    if args.models_command == "list":
        return _models_list(catalogue)
    return _models_download(args, catalogue)


def _models_list(catalogue: dict[str, ModelSpec]) -> int:
    rows = [("name", "size", "license", "cached")]
    for spec in sorted(catalogue.values(), key=lambda s: s.name):
        rows.append(
            (spec.name, _megabytes(spec.size), spec.license, "yes" if is_cached(spec) else "no")
        )
    widths = [max(len(row[i]) for row in rows) for i in range(4)]
    for row in rows:
        print(
            "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        )
    return 0


def _models_download(args: argparse.Namespace, catalogue: dict[str, ModelSpec]) -> int:
    config_path = resolve_config_path(args.config, None)
    registry = Registry.from_entry_points()
    offline = False
    config: PipelineConfig | None = None
    if args.config is not None or not (args.all or args.names):
        loaded = _load_and_validate(config_path, registry)
        if loaded is None:
            return 1
        config = loaded[0]
    else:  # explicit names without a config: the built-in default decides about offline mode
        config = load_config(config_path)
    offline = is_offline(config.offline)
    specs: list[ModelSpec]
    if args.all:
        specs = sorted(catalogue.values(), key=lambda s: s.name)
    elif args.names:
        unknown = [name for name in args.names if name not in catalogue]
        if unknown:
            known = ", ".join(sorted(catalogue)) or "none"
            return _fail(f"unknown model(s): {', '.join(unknown)} (known: {known})")
        specs = [catalogue[name] for name in dict.fromkeys(args.names)]
    else:
        specs, problems = required_models(config, registry, catalogue)
        if problems:
            return _fail("; ".join(problems))
    if not specs:
        print("nothing to download")
        return 0
    return _download_all(specs, offline)


def _download_all(specs: list[ModelSpec], offline: bool) -> int:
    for spec in specs:
        if is_cached(spec):
            print(f"{spec.name}: already downloaded")
            continue
        if offline:
            return _fail(
                f"cannot download {spec.name!r}: offline mode is on "
                "([models] offline in the config or NIGHTLAB_OFFLINE)"
            )
        print(f"{spec.name}: downloading {_megabytes(spec.size)} ...")
        try:
            path = ensure_model(spec)
        except ModelError as exc:
            return _fail(str(exc))
        print(f"{spec.name}: saved to {path}")
    return 0

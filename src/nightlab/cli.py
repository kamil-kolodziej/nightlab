"""Command-line interface."""

import argparse
import logging
import os
import signal
import sys
from collections.abc import Sequence
from pathlib import Path
from types import FrameType
from typing import Any, TextIO

from nightlab import __version__, skin_check
from nightlab.compare import DEFAULT_SIDE, compare
from nightlab.config import (
    ConfigError,
    PipelineConfig,
    load_config,
    resolve_config_path,
    validate,
)
from nightlab.engine import run
from nightlab.job import (
    Job,
    JobError,
    check_import_input,
    clean_job,
    create_job,
    job_exists,
    job_lock,
    needs_confirmation,
    open_job,
    sweep_stale,
)
from nightlab.models import (
    ModelError,
    ModelSpec,
    ensure_model,
    is_cached,
    is_offline,
    load_catalogue,
)
from nightlab.photos import supported_files
from nightlab.progress import Progress
from nightlab.registry import Registry
from nightlab.report import RunReport, escape_control
from nightlab.requirements import check_requirements, required_models
from nightlab.review import DEFAULT_PORT as DEFAULT_REVIEW_PORT
from nightlab.review import ReviewError, selection_step, serve
from nightlab.storage import DiskSpaceError
from nightlab.vlm import VlmError

log = logging.getLogger("nightlab")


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
        "--input", "-i", type=_absolute, help="input folder (read only at job creation)"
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
    run_p.add_argument(
        "--no-progress", action="store_true", help="do not show the progress of the run"
    )
    run_p.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    clean_p = sub.add_parser("clean", help="empty all step folders of a job")
    clean_p.add_argument("--output", "-o", type=_absolute, required=True)
    clean_p.add_argument("--yes", "-y", action="store_true", help="do not ask for confirmation")
    clean_p.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    sub.add_parser("tools", help="list installed tools")

    compare_p = sub.add_parser(
        "compare", help="write a before/after comparison of the photos of a job"
    )
    compare_p.add_argument("--job", "-j", type=_absolute, required=True, help="the nightlab job")
    compare_p.add_argument(
        "--output",
        "-o",
        type=_absolute,
        required=True,
        help="folder for the comparison (index.html and the pictures)",
    )
    compare_p.add_argument(
        "--side",
        type=int,
        default=DEFAULT_SIDE,
        help="the long side of one half of the comparison picture (default: %(default)s)",
    )

    review_p = sub.add_parser("review", help="show the photos of a job and decide which ones stay")
    review_p.add_argument("--job", "-j", type=_absolute, required=True, help="the nightlab job")
    review_p.add_argument(
        "--port",
        type=int,
        default=DEFAULT_REVIEW_PORT,
        help="the port of the review page (default: %(default)s)",
    )

    skin_p = sub.add_parser("skin", help="show the colour of the skin of every face")
    skin_p.add_argument(
        "--job",
        "-j",
        type=_absolute,
        help="a nightlab job folder (reads what the guard measured in report.json)",
    )
    skin_p.add_argument(
        "--config",
        "-c",
        type=_absolute,
        help="pipeline.toml whose [skin] thresholds are used (default: built-in)",
    )
    skin_p.add_argument("paths", nargs="*", type=_absolute, help="photos or folders to measure")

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
    if args.command == "skin":
        return _cmd_skin(args)
    if args.command == "compare":
        return _cmd_compare(args)
    if args.command == "review":
        return _cmd_review(args)
    progress = Progress(enabled=not getattr(args, "no_progress", False))
    handlers = _setup_logging(getattr(args, "verbose", False), progress)
    previous_handler = _install_sigterm()
    try:
        if args.command == "run":
            return _cmd_run(args, handlers, progress)
        return _cmd_clean(args)
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130
    except SystemExit as exc:  # SIGTERM handler (143); temp dirs were cleaned while unwinding
        print("error: terminated", file=sys.stderr)
        return exc.code if isinstance(exc.code, int) else 1
    except (OSError, VlmError, DiskSpaceError) as exc:
        return _fail(str(exc))
    finally:
        progress.finish()
        _restore_sigterm(previous_handler)
        _teardown_logging(handlers)


def _install_sigterm() -> Any:
    def handler(signum: int, frame: FrameType | None) -> None:
        raise SystemExit(128 + signum)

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


class _ConsoleHandler(logging.StreamHandler[TextIO]):
    """Writes the log to the terminal and keeps the progress line intact."""

    def __init__(self, progress: Progress | None = None) -> None:
        super().__init__(sys.stderr)
        self.progress = progress

    def emit(self, record: logging.LogRecord) -> None:
        if self.progress is None:
            super().emit(record)
            return
        self.progress.clear()
        try:
            super().emit(record)
        finally:
            self.progress.redraw()


def _setup_logging(verbose: bool, progress: Progress | None = None) -> list[logging.Handler]:
    console = _ConsoleHandler(progress)
    console.setLevel(logging.DEBUG if verbose else logging.WARNING)
    console.setFormatter(_SafeFormatter("%(levelname)s: %(message)s"))
    log.setLevel(logging.DEBUG)
    log.addHandler(console)
    return [console]


def _attach_log_file(job: Job, handlers: list[logging.Handler], verbose: bool) -> None:
    file_handler = logging.FileHandler(job.log_path, encoding="utf-8")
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


def _cmd_run(args: argparse.Namespace, handlers: list[logging.Handler], progress: Progress) -> int:
    output: Path = args.output
    registry = Registry.from_entry_points()
    exists = job_exists(output)
    snapshot = output / ".nightlab" / "pipeline.toml" if exists else None
    config_path = resolve_config_path(args.config, snapshot)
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
                report = run(job, config, registry, progress=progress)
                log.info("run finished: %d error(s)", report.error_count)
    except JobError as exc:
        return _fail(str(exc))

    progress.finish()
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
        return open_job(args.output, args.input)
    return create_job(args.output, args.input, config_path, config, registry)


def _dry_run(
    args: argparse.Namespace, config: PipelineConfig, registry: Registry, exists: bool
) -> RunReport:
    if exists:
        if args.input is not None:
            log.warning("job already exists: --input is ignored (input is read only at creation)")
        return run(open_job(args.output), config, registry, dry_run=True)
    tools = config.steps["import"].tools
    name = tools[0] if tools else None
    tool = registry.get("import", name) if name else None
    check_import_input(tool, name, args.input)
    seeds: dict[str, int] = {}
    if tool is not None and tool.needs_input:
        seeds = {stem: 1 for stem in {p.stem for p in supported_files(args.input)}}
    return run(Job(args.output), config, registry, dry_run=True, initial_positions=seeds)


def _print_report(report: RunReport, show_hints: bool = True) -> None:
    if report.dry_run:
        print("dry run: nothing was written")
    print(report.render(show_hints))
    if report.problems:
        print("\n" + report.render_problems())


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


# ------------------------------------------------------------------------- compare
def _cmd_compare(args: argparse.Namespace) -> int:
    """Write the before/after comparison of a job into a folder."""
    if args.side < 100:
        return _fail(f"--side must be at least 100 (got {args.side})")
    try:
        job = open_job(args.job)
    except JobError as exc:
        return _fail(str(exc))
    try:
        with job_lock(job):
            items = compare(job, args.output, args.side)
    except JobError as exc:
        return _fail(str(exc))
    rejected = sum(1 for item in items if item.rejected)
    print(
        f"comparison of {len(items)} photo(s) ({len(items) - rejected} kept, "
        f"{rejected} rejected) written to {args.output}"
    )
    print(f"open {args.output / 'index.html'} in a browser")
    return 0


# ------------------------------------------------------------------------- review
def _cmd_review(args: argparse.Namespace) -> int:
    """Show the review page: the owner decides which photos stay."""
    if not 1 <= args.port <= 65535:
        return _fail(f"--port must be from 1 to 65535 (got {args.port})")
    try:
        job = open_job(args.job)
    except JobError as exc:
        return _fail(str(exc))
    step = selection_step(job)
    try:
        serve(job, step, args.port)
    except JobError as exc:
        return _fail(str(exc))
    except ReviewError as exc:
        return _fail(str(exc))
    return 0


# --------------------------------------------------------------------------- skin
def _cmd_skin(args: argparse.Namespace) -> int:
    """Show the colour of the skin of every face: what the guard measured and did in a job,
    or the colour of the faces of the given photos."""
    if args.job is None and not args.paths:
        return _fail("give a job folder (--job) or the photos to measure")
    if args.job is not None:
        report = Job(args.job).report_path
        rows = skin_check.rows_from_report(report)
        if not rows:
            return _fail(f"no skin measurements in {report}")
    else:
        config_path = resolve_config_path(args.config, None)
        try:
            config = load_config(config_path)
        except ConfigError as exc:
            return _fail(f"invalid configuration ({config_path}): {'; '.join(exc.problems)}")
        try:
            rows = skin_check.check_paths(list(args.paths), config.skin)
        except ModelError as exc:
            return _fail(str(exc))
    print(skin_check.render(rows))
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

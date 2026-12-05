"""Command-line interface."""

import argparse
import logging
import signal
import sys
from collections.abc import Sequence
from pathlib import Path
from types import FrameType
from typing import Any

from nightlab import __version__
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
from nightlab.photos import scan_folder
from nightlab.registry import Registry
from nightlab.report import RunReport

log = logging.getLogger("nightlab")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nightlab",
        description="Automatic, resumable photo post-processing driven by plain folders.",
    )
    parser.add_argument("--version", action="version", version=f"nightlab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="create a job (first run) and reconcile all steps")
    run_p.add_argument("--output", "-o", type=Path, required=True, help="output folder (the job)")
    run_p.add_argument("--input", "-i", type=Path, help="input folder (read only at job creation)")
    run_p.add_argument("--config", "-c", type=Path, help="pipeline.toml (default: job or built-in)")
    run_p.add_argument(
        "--dry-run", action="store_true", help="show what would be done, write nothing"
    )
    run_p.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    clean_p = sub.add_parser("clean", help="empty all step folders of a job")
    clean_p.add_argument("--output", "-o", type=Path, required=True)
    clean_p.add_argument("--yes", "-y", action="store_true", help="do not ask for confirmation")
    clean_p.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    sub.add_parser("tools", help="list installed tools")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "tools":
        return _cmd_tools()
    handlers = _setup_logging(getattr(args, "verbose", False))
    previous_handler = _install_sigterm()
    try:
        if args.command == "run":
            return _cmd_run(args, handlers)
        return _cmd_clean(args)
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130
    except SystemExit as exc:  # SIGTERM handler (143); temp dirs were cleaned while unwinding
        print("error: terminated", file=sys.stderr)
        return exc.code if isinstance(exc.code, int) else 1
    except OSError as exc:
        return _fail(str(exc))
    finally:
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
def _setup_logging(verbose: bool) -> list[logging.Handler]:
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.DEBUG if verbose else logging.WARNING)
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    log.setLevel(logging.DEBUG)
    log.addHandler(console)
    return [console]


def _attach_log_file(job: Job, handlers: list[logging.Handler], verbose: bool) -> None:
    file_handler = logging.FileHandler(job.log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.addHandler(file_handler)
    handlers.append(file_handler)


def _teardown_logging(handlers: list[logging.Handler]) -> None:
    for handler in handlers:
        log.removeHandler(handler)
        handler.close()


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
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


def _cmd_run(args: argparse.Namespace, handlers: list[logging.Handler]) -> int:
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

    try:
        if args.dry_run:
            report = _dry_run(args, config, registry, exists)
        else:
            job = _prepare_job(args, config, config_path, registry, exists)
            with job_lock(job):
                sweep_stale(job)
                _attach_log_file(job, handlers, args.verbose)
                log.info("run started (output %s, config %s)", output, config_path)
                report = run(job, config, registry)
                log.info("run finished: %d error(s)", report.error_count)
    except JobError as exc:
        return _fail(str(exc))

    _print_report(report)
    return 0 if report.ok else 1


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
        seeds = {stem: 1 for stem in scan_folder(args.input)}
    return run(Job(args.output), config, registry, dry_run=True, initial_positions=seeds)


def _print_report(report: RunReport) -> None:
    if report.dry_run:
        print("dry run: nothing was written")
    print(report.render_table())
    if report.problems:
        print(f"\n{report.error_count} error(s):")
        for problem in report.problems:
            print(f"  {problem.step}: {problem.photo}: {problem.message}")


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
    rows = [("tool", "steps", "accepts", "produces")]
    for info in registry.all():
        rows.append(
            (
                info.name,
                ",".join(info.steps),
                ",".join(info.accepts) or "-",
                info.produces or ("same" if info.accepts else "-"),
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(4)]
    for row in rows:
        print(
            "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        )
    for warning in registry.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    return 0

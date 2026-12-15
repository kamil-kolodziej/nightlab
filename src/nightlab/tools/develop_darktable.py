"""`darktable` develop tool: RAW to 16-bit TIFF with `darktable-cli`.

The RAW file is copied into a private working folder, darktable's configuration, cache and
library live there too, and sidecar writing is switched off, so neither the original nor the
user's darktable installation is touched. Only with
`use_user_config = true` are the user's styles read from `~/.config/darktable`.
"""

import glob
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from nightlab.kinds import kind_of
from nightlab.tools.base import PhotoError, ToolContext, check_unknown_options, is_nan
from nightlab.tools.external import run_program

PROGRAM = "darktable-cli"
DEFAULT_TIMEOUT = 300.0


class DarktableDevelop:
    name = "darktable"
    steps = frozenset({"develop"})
    accepts = frozenset({"raw"})
    produces: str | None = "tiff"
    requires_packages: tuple[str, ...] = ()
    requires_programs = (PROGRAM,)
    requires_models: tuple[str, ...] = ()

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(options, {"style", "use_user_config", "xmp", "timeout"})
        style = options.get("style")
        if "style" in options and (
            not isinstance(style, str) or not style.strip() or style.startswith("-")
        ):
            errors.append("style must be a non-empty style name that does not start with '-'")
        flag = options.get("use_user_config", False)
        if not isinstance(flag, bool):
            errors.append("use_user_config must be true or false")
        elif "style" in options and not flag:
            errors.append(
                "style needs use_user_config = true (styles live in your darktable configuration)"
            )
        if options.get("xmp", "auto") not in ("auto", "none"):
            errors.append('xmp must be "auto" or "none"')
        if "timeout" in options:
            value = options["timeout"]
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or is_nan(value)
                or value <= 0
            ):
                errors.append("timeout must be a positive number of seconds")
        return errors

    def run(self, input_path: Path, out_dir: Path, ctx: ToolContext) -> Path:
        timeout = float(ctx.options.get("timeout", DEFAULT_TIMEOUT))
        work = Path(tempfile.mkdtemp(prefix=".tmp-", dir=out_dir))
        try:
            raw = _bring_into(work, input_path)
            sidecar = None
            if ctx.options.get("xmp", "auto") == "auto":
                sidecar = _find_sidecar(input_path, ctx.source_files, work)
            output = work / f"{input_path.stem}.tif"
            command = self._command(raw, sidecar, output, work, ctx)
            result = run_program(command, timeout, cwd=work)
            if result.returncode != 0:
                if "lock" in result.error_text.lower():
                    raise PhotoError(
                        "darktable reports a locked configuration or library; close darktable "
                        f"(or do not use use_user_config) and retry: {result.error_text}"
                    )
                raise PhotoError(
                    f"darktable-cli failed (exit code {result.returncode}): {result.error_text}"
                )
            produced = _find_output(work, input_path.stem)
            final = out_dir / f"{input_path.stem}.tif"
            os.replace(produced, final)
            return final
        finally:
            shutil.rmtree(work, ignore_errors=True)

    @staticmethod
    def _command(
        raw: Path, sidecar: Path | None, output: Path, work: Path, ctx: ToolContext
    ) -> list[str]:
        command = [PROGRAM, str(raw)]
        if sidecar is not None:
            command.append(str(sidecar))
        command.append(str(output))
        if ctx.options.get("style"):
            command += ["--style", str(ctx.options["style"])]
        configdir = work / "config"
        if ctx.options.get("use_user_config", False):
            _copy_user_config(configdir)
        command += [
            "--core",
            "--configdir",
            str(configdir),
            "--cachedir",
            str(work / "cache"),
            "--library",
            ":memory:",
            "--conf",
            "write_sidecar_files=never",
            "--conf",
            "plugins/imageio/format/tiff/bpp=16",
        ]
        return command


def user_config_dir() -> Path:
    """The user's darktable configuration folder (`$XDG_CONFIG_HOME` if absolute)."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg and os.path.isabs(xdg) else Path.home() / ".config"
    return base / "darktable"


def _copy_user_config(target: Path) -> None:
    """Copy what styles need (darktablerc, data.db, styles/) into the private `target`.

    darktable-cli always runs on this copy, so it can never modify the user's own files.
    """
    source = user_config_dir()
    if not source.is_dir():
        raise PhotoError(f"no darktable configuration found at {source}")
    target.mkdir(parents=True, exist_ok=True)
    for name in ("darktablerc", "data.db"):
        if (source / name).is_file():
            shutil.copyfile(source / name, target / name)
    if (source / "styles").is_dir():
        shutil.copytree(source / "styles", target / "styles", symlinks=False, dirs_exist_ok=True)


def _bring_into(work: Path, source: Path) -> Path:
    """A copy of the RAW in the working folder; darktable only sees this one.

    Never a hard link: a new link changes the original's link count and with it its status
    change time, which the batch guard reports as the tool modifying its input. `copy2` keeps
    the original's timestamps (it only reads the source), so darktable sees the same file times.
    """
    target = work.absolute() / source.name
    shutil.copy2(source.resolve(), target)
    return target


def _find_sidecar(input_path: Path, source_files: list[Path], work: Path) -> Path | None:
    """A darktable sidecar (`<raw name>.xmp` or `<stem>.xmp`) next to the original RAW."""
    candidates = [input_path, *(p for p in source_files if kind_of(p) == "raw")]
    for candidate in candidates:
        real = candidate.resolve()
        for name in (f"{real.name}.xmp", f"{real.stem}.xmp"):
            sidecar = real.with_name(name)
            if sidecar.is_file():
                copy = work / "sidecar.xmp"
                shutil.copyfile(sidecar, copy)
                return copy
    return None


def _find_output(work: Path, stem: str) -> Path:
    """The TIFF darktable wrote (it appends `_01` etc. if the name was taken)."""
    expected = work / f"{stem}.tif"
    if expected.is_file():
        return expected
    others = sorted(p for p in work.glob(f"{glob.escape(stem)}*.tif") if p.is_file())
    if others:
        return others[0]
    raise PhotoError("darktable-cli did not produce an output file")

"""Helpers for building test inputs and configs."""

from pathlib import Path


def make_input(folder: Path, names: list[str]) -> Path:
    """Create a folder with small distinct files (content derived from the name)."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(f"content-of-{name}".encode())
    return folder


#: Most tests look at the files every step leaves behind, so they keep them unless the test
#: brings its own `[storage]` table.
KEEP_FILES = "\n[storage]\nkeep_intermediates = true\nclean_delivered = false\n"


def write_config(path: Path, extra: str = "", **steps: str) -> Path:
    """Write a simple pipeline config; keyword names are step names ('import_tool' -> import)."""
    values = {
        "import": "link",
        "cull": "none",
        "develop": "none",
        "local": "none",
        "style": "none",
        "retouch": "none",
        "crop": "none",
        "export": "none",
        "deliver": "copy",
    }
    for key, value in steps.items():
        values["import" if key == "import_tool" else key] = value
    lines = ["[steps]"]
    for step, value in values.items():
        if value.startswith("["):
            lines.append(f"{step} = {value}")
        else:
            lines.append(f'{step} = "{value}"')
    keep = "" if "[storage]" in extra else KEEP_FILES
    path.write_text("\n".join(lines) + "\n" + extra + keep)
    return path


def hidden_files(root: Path) -> list[str]:
    """Leftover temporary entries (`.tmp*`) anywhere below `root`."""
    return sorted(str(p.relative_to(root)) for p in root.rglob(".tmp*"))

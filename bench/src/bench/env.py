"""Load settings such as the API key from a `.env` file, so they needn't be exported by hand.

The nearest `.env` is used, looking from a folder up to the repo root (the folder holding `.git`), never
above it; outside a repo, only the folder itself. Lines are `NAME=value`; blank lines and `#` comments are
skipped, and an `export ` prefix and matching quotes around the value are dropped. A variable already set
in the environment wins. Values are never printed, not even in an error.
"""

import os
from pathlib import Path

from bench.errors import BenchError


def load_env(start: Path) -> Path | None:
    """Load the nearest `.env` from `start` up to the repo root into the environment; return its path, or
    None if there is none."""
    path = _find(start.resolve())
    if path is None:
        return None
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, value = line.removeprefix("export ").partition("=")
        name, value = name.strip(), value.strip()
        if not sep or not name.isidentifier():
            raise BenchError(f"{path}, line {number}: expected NAME=value")  # the line itself may be a secret
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(name, value)
    return path


def _find(folder: Path) -> Path | None:
    upward = [folder, *folder.parents]
    root = next((i for i, candidate in enumerate(upward) if (candidate / ".git").exists()), 0)
    return next((c / ".env" for c in upward[: root + 1] if (c / ".env").is_file()), None)

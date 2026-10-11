"""File helpers shared across the bench: versioned prompt files, and writes a reader never sees half of."""

import os
from pathlib import Path

from bench.errors import BenchError


def read_prompt(root: Path, name: str) -> str:
    """`prompts/<name>.md` under the bench folder; a missing prompt is a clear error."""
    path = root / "prompts" / f"{name}.md"
    if not path.is_file():
        raise BenchError(f"prompt not found: {path}")
    return path.read_text(encoding="utf-8")


def write_atomic(path: Path, text: str) -> None:
    """Write through a temporary file and a rename, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)

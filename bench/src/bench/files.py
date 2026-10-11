"""File helpers shared across the bench: versioned prompt files, and writes a reader never sees half of."""

import json
import os
from pathlib import Path
from typing import Any

from bench.errors import BenchError


def read_prompt(root: Path, name: str) -> str:
    """`prompts/<name>.md` under the bench folder; a missing prompt is a clear error."""
    path = root / "prompts" / f"{name}.md"
    if not path.is_file():
        raise BenchError(f"prompt not found: {path}")
    return path.read_text(encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """The records in a JSONL file; empty if there is none. A line that isn't JSON (a crash mid-write) is skipped:
    callers that must not skip one, like spend recovery, read the file themselves."""
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def read_json(path: Path) -> dict[str, Any]:
    """A JSON object from a file; empty if there is none or it can't be read."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_atomic(path: Path, text: str) -> None:
    """Write through a temporary file and a rename, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)

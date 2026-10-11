import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

BENCH = Path(__file__).parents[1]
FIXTURE_PERSONAS = Path(__file__).parent / "fixtures" / "personas"


@pytest.fixture
def bench_root(tmp_path: Path) -> Path:
    """A throwaway bench folder: the committed bench.yaml and prompts, plus fixture personas."""
    root = tmp_path / "bench"
    root.mkdir()
    shutil.copy(BENCH / "bench.yaml", root / "bench.yaml")
    shutil.copytree(BENCH / "prompts", root / "prompts")
    shutil.copytree(FIXTURE_PERSONAS, root / "personas")
    return root


EditConfig = Callable[[Callable[[dict[str, Any]], object]], None]


@pytest.fixture
def edit_config(bench_root: Path) -> EditConfig:
    """Change the throwaway bench.yaml, e.g. `edit_config(lambda c: c["run"].update(max_turns=3))`."""

    def edit(change: Callable[[dict[str, Any]], object]) -> None:
        path = bench_root / "bench.yaml"
        config = yaml.safe_load(path.read_text())
        change(config)
        path.write_text(yaml.safe_dump(config))

    return edit

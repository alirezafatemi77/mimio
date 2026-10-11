import shutil
from pathlib import Path

import pytest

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

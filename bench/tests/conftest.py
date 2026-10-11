import json
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from bench.agents import register, unregister
from bench.agents.base import AgentTurn, Usage
from bench.config import Config
from bench.llm import LLMClient

BENCH = Path(__file__).parents[1]
FIXTURE_PERSONAS = Path(__file__).parent / "fixtures" / "personas"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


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


class EchoAgent:
    """A simple fake agent for tests, registered through the §7 interface. Makes no model calls."""

    name = "echo"

    def __init__(self, client: LLMClient, config: Config, prompts: Path) -> None:
        pass

    def start_session(self, user_id: str, session_no: int) -> None:
        pass

    def respond(self, user_message: str) -> AgentTurn:
        return AgentTurn(reply=f"echo: {user_message}", usage=Usage(tokens_in=0, tokens_out=0, latency_ms=0, calls=0))


@pytest.fixture
def echo_agent() -> Iterator[str]:
    register(EchoAgent.name, EchoAgent)
    yield EchoAgent.name
    unregister(EchoAgent.name)


def add_persona(root: Path, persona_id: str, **changes: object) -> None:
    """Copy the p07 fixture under another ID into the throwaway bench."""
    data = yaml.safe_load((FIXTURE_PERSONAS / "p07_reassurance.yaml").read_text())
    data.update(id=persona_id, **changes)
    (root / "personas" / f"{persona_id}.yaml").write_text(yaml.safe_dump(data))

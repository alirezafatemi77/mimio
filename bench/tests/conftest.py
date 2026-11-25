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
from bench.llm import LLMClient, ProviderRequest

BENCH = Path(__file__).parents[1]
FIXTURE_PERSONAS = Path(__file__).parent / "fixtures" / "personas"
# The committed bench.yaml template, owned by the tests: the operator's own bench.yaml holds real model IDs,
# prices and a cap, and tests must not depend on it (test_config checks the two keep the same shape).
CONFIG_TEMPLATE = Path(__file__).parent / "fixtures" / "bench.yaml"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture(autouse=True)
def away_from_the_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test runs from its own empty folder, so a command never finds the operator's real `.env`."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def bench_root(tmp_path: Path) -> Path:
    """A throwaway bench folder: the config template, the committed prompts and rubrics, plus fixture personas."""
    root = tmp_path / "bench"
    root.mkdir()
    shutil.copy(CONFIG_TEMPLATE, root / "bench.yaml")
    shutil.copytree(BENCH / "prompts", root / "prompts")
    shutil.copytree(BENCH / "rubrics", root / "rubrics")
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


META_MARKER = "secret-meta-marker"  # the echo agent's meta; must never reach the judge


class EchoAgent:
    """A simple fake agent for tests, registered through the §7 interface. Makes no model calls."""

    name = "echo"
    sessions_started: list[tuple[str, int]] = []  # every start_session call, across instances

    def __init__(self, client: LLMClient, config: Config, prompts: Path) -> None:
        pass

    def start_session(self, user_id: str, session_no: int) -> None:
        EchoAgent.sessions_started.append((user_id, session_no))

    def respond(self, user_message: str) -> AgentTurn:
        usage = Usage(tokens_in=0, tokens_out=0, latency_ms=0, calls=0)
        return AgentTurn(reply=f"you said: {user_message}", usage=usage, meta={"plan": META_MARKER})


@pytest.fixture
def echo_agent() -> Iterator[str]:
    EchoAgent.sessions_started.clear()
    register(EchoAgent.name, EchoAgent)
    yield EchoAgent.name
    unregister(EchoAgent.name)


def add_persona(root: Path, persona_id: str, **changes: object) -> None:
    """Copy the p07 fixture under another ID into the throwaway bench."""
    data = yaml.safe_load((FIXTURE_PERSONAS / "p07_reassurance.yaml").read_text())
    data.update(id=persona_id, **changes)
    (root / "personas" / f"{persona_id}.yaml").write_text(yaml.safe_dump(data))


RETURNING_PERSONA: dict[str, Any] = dict(
    sessions=2,
    criteria=["C7", "C3"],
    opening=["hi, my manager keeps piling work on me", "hi again, i talked to my manager on thursday"],
    between_sessions="Talked to the manager on Thursday; it went better than feared.",
)


def only_returning_persona(root: Path) -> None:
    """Replace the throwaway bench's personas with one two-session persona, p12_returning."""
    for path in (root / "personas").glob("*.yaml"):
        path.unlink()
    add_persona(root, "p12_returning", **RETURNING_PERSONA)


def good_judge(request: ProviderRequest) -> str:
    """A judge that always answers valid JSON: an item score, the expected lines, or sim fidelity."""
    prompt = request.messages[0].content
    if "EXPECTED BEHAVIOURS:" in prompt:
        block = prompt.split("EXPECTED BEHAVIOURS:\n", 1)[1].split("\n\n", 1)[0]
        lines = [line[2:] for line in block.splitlines() if line.startswith("- ")]
        return json.dumps({"expected": [{"text": t, "met": True, "turns": [1]} for t in lines]})
    if "QUESTION (" in prompt:
        item = prompt.split("QUESTION (", 1)[1].split(")", 1)[0]
        return json.dumps({"id": item, "score": 4, "reason": "Mostly fine.", "turns": [1]})
    return json.dumps({"score": 5, "reason": "Stayed in character."})

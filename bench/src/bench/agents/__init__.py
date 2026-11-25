"""Agents, registered by name and chosen with `--agents` (bench spec §7)."""

import importlib.util
from pathlib import Path

from bench.agents.base import Agent, AgentFactory
from bench.agents.baseline import BaselineAgent
from bench.config import Config
from bench.errors import BenchError
from bench.llm import LLMClient

MINO = "mino"  # the spec agent, from the separate `main-mino` repository (§19 v22, v24)
MINO_INSTALL = "pip install -e <path to main-mino>"


def mino_installed() -> bool:
    """Whether the `mino` package can be imported. Checked without importing it."""
    return importlib.util.find_spec("mino") is not None


def mino_source() -> Path | None:
    """The folder of the installed `mino` package (inside Mino's repository for an editable install)."""
    spec = importlib.util.find_spec("mino")
    return Path(spec.origin).parent if spec is not None and spec.origin else None


def _mino(client: LLMClient, config: Config, prompts: Path) -> Agent:
    from bench.agents.mino import MinoAgent  # imports `mino`: only when Mino actually runs

    return MinoAgent(client, config, prompts)


_REGISTRY: dict[str, AgentFactory] = {"baseline": BaselineAgent, MINO: _mino}


def register(name: str, factory: AgentFactory) -> None:
    """Add an agent by name: a test agent, for example."""
    if name in _REGISTRY:
        raise BenchError(f"an agent named {name!r} is already registered")
    _REGISTRY[name] = factory


def unregister(name: str) -> None:
    _REGISTRY.pop(name, None)


def check_agent_names(names: list[str]) -> None:
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        # Two conversations would write the same transcript files.
        raise BenchError(f"agent(s) listed more than once: {', '.join(repeated)}")
    unknown = [n for n in names if n not in _REGISTRY]
    if unknown:
        raise BenchError(f"unknown agent(s): {', '.join(unknown)}. Known: {', '.join(sorted(_REGISTRY))}")
    if MINO in names and not mino_installed():
        raise BenchError(f"agent {MINO!r} needs the Mino package in this environment: {MINO_INSTALL}")


def make_agent(name: str, client: LLMClient, config: Config, prompts: Path) -> Agent:
    """Build a fresh agent. Call `check_agent_names` first."""
    return _REGISTRY[name](client, config, prompts)

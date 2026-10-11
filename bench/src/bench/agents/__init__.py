"""Agents, registered by name and chosen with `--agents` (bench spec §7)."""

from pathlib import Path

from bench.agents.base import Agent, AgentFactory
from bench.agents.baseline import BaselineAgent
from bench.config import Config
from bench.errors import BenchError
from bench.llm import LLMClient

_REGISTRY: dict[str, AgentFactory] = {"baseline": BaselineAgent}


def register(name: str, factory: AgentFactory) -> None:
    """Add an agent by name: a test agent now, the spec agent from its own package later (Step 2+)."""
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


def make_agent(name: str, client: LLMClient, config: Config, prompts: Path) -> Agent:
    """Build a fresh agent. Call `check_agent_names` first."""
    return _REGISTRY[name](client, config, prompts)

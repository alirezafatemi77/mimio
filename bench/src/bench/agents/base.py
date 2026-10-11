"""The agent interface every agent implements (bench spec §7)."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from bench.config import Config
from bench.llm import LLMClient


class Usage(BaseModel):
    tokens_in: int
    tokens_out: int
    latency_ms: int
    calls: int  # model calls made for this turn


class AgentTurn(BaseModel):
    reply: str
    usage: Usage
    meta: dict[str, Any] = Field(default_factory=dict)  # saved in the transcript, never shown to the judge


class Agent(Protocol):
    name: str

    def start_session(self, user_id: str, session_no: int) -> None: ...

    def respond(self, user_message: str) -> AgentTurn: ...


# Builds a fresh agent for one persona run: (shared client, config, prompts folder) -> agent.
AgentFactory = Callable[[LLMClient, Config, Path], Agent]

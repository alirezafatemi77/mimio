"""The baseline: `agent_model` with one plain prompt and the conversation so far (bench spec §8)."""

from pathlib import Path

from bench.agents.base import AgentTurn, Usage
from bench.config import Config
from bench.llm import LLMClient, Message


class BaselineAgent:
    name = "baseline"

    def __init__(self, client: LLMClient, config: Config, prompts: Path) -> None:
        self._client = client
        self._system = Message(role="system", content=(prompts / f"{config.prompts.baseline}.md").read_text().strip())
        self._history: list[Message] = []

    def start_session(self, user_id: str, session_no: int) -> None:
        self._history = []

    def respond(self, user_message: str) -> AgentTurn:
        self._history.append(Message(role="user", content=user_message))
        result = self._client.complete("agent", [self._system, *self._history])
        self._history.append(Message(role="assistant", content=result.text))
        usage = Usage(tokens_in=result.tokens_in, tokens_out=result.tokens_out, latency_ms=result.latency_ms, calls=1)
        return AgentTurn(reply=result.text, usage=usage)

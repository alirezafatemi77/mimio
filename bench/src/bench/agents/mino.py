"""The Mino adapter: runs Mino (the `main-mino` repository) as a bench agent (bench spec §7, §19 v24).

Mino never imports the bench. This module uses only the names exported from the `mino` package root
and follows the contract in Mino's README ("Driving Mino"):

- Mino's calls go through the bench's `LLMClient` as role `agent`, so they are capped, logged and use
  the baseline's model settings. Of `MinoConfig`, only the guidance versions apply; `sessions_dir`
  stays unset, so Mino keeps nothing on disk.
- Provider errors (`openai.APIError`) become `mino.ModelError`. Everything else, `BudgetExhausted`
  above all, passes through unwrapped: Mino logs a `ModelError` from its notes call and carries on,
  so a wrapped cap hit would not stop the run.
- Each turn makes two calls, the reply and then the notes. `usage` covers both, and a failed call
  still counts.
"""

import time
from importlib.resources import files
from pathlib import Path

import mino
import openai

from bench.agents.base import AgentTurn, Usage
from bench.config import Config
from bench.llm import LLMClient
from bench.llm import Message as BenchMessage


def notes_guidance() -> str:
    """The notes writer's guidance text, as the installed Mino sends it (for the dry-run estimate)."""
    version = mino.MinoConfig().notes_guidance_version
    return (files("mino") / "guidance" / f"{version}.md").read_text(encoding="utf-8")


class BenchModelClient:
    """Mino's `ModelClient` over the bench's client, with this turn's totals."""

    def __init__(self, client: LLMClient) -> None:
        self._client = client
        self._calls = self._tokens_in = self._tokens_out = self._latency_ms = 0

    def start_turn(self) -> None:
        self._calls = self._tokens_in = self._tokens_out = self._latency_ms = 0

    def usage(self) -> Usage:
        """This turn's totals over both calls."""
        return Usage(tokens_in=self._tokens_in, tokens_out=self._tokens_out, latency_ms=self._latency_ms, calls=self._calls)

    def complete(self, messages: list[mino.Message]) -> mino.ModelReply:
        self._calls += 1
        start = time.perf_counter()
        try:
            result = self._client.complete("agent", [BenchMessage(role=m.role, content=m.content) for m in messages])
        except openai.APIError as e:  # only provider errors; BudgetExhausted and the rest stay unwrapped
            status = e.status_code if isinstance(e, openai.APIStatusError) else None
            raise mino.ModelError(status_code=status, error_code=e.code) from e  # never the provider's message
        finally:
            self._latency_ms += round((time.perf_counter() - start) * 1000)
        self._tokens_in += result.tokens_in
        self._tokens_out += result.tokens_out
        return mino.ModelReply(text=result.text, tokens_in=result.tokens_in, tokens_out=result.tokens_out)


class MinoAgent:
    name = "mino"

    def __init__(self, client: LLMClient, config: Config, prompts: Path) -> None:
        # `config` and `prompts` are the bench's: Mino brings its own guidance, and the client its model settings.
        self._model = BenchModelClient(client)
        self._config = mino.MinoConfig()
        self._earlier: list[mino.Session] = []  # this person's finished sessions, oldest first
        self._session: mino.Session | None = None

    def start_session(self, user_id: str, session_no: int) -> None:
        if session_no == 1:
            self._earlier = []
        elif self._session is not None:
            self._earlier.append(self._session)
        session_id = f"{user_id.replace('/', '_')}_s{session_no}"  # one safe folder name: p01/run1 -> p01_run1_s1
        self._session = mino.new_session(session_id, earlier=self._earlier)

    def respond(self, user_message: str) -> AgentTurn:
        if self._session is None:
            raise RuntimeError("start_session must be called before respond")
        self._model.start_turn()
        reply = mino.run_turn(self._session, user_message, self._model, self._config)
        turn = self._session.turn_count
        latency = {c.kind: c.latency_ms for c in self._session.calls if c.turn == turn}
        return AgentTurn(
            reply=reply,
            usage=self._model.usage(),
            meta={"reply_latency_ms": latency["reply"], "notes_latency_ms": latency.get("notes")},  # None: notes call failed
        )

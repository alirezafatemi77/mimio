"""The baseline: `agent_model` with one plain prompt and the conversation so far (bench spec §8).

In a second session it also sees the whole first session, under the Appendix A heading. That framing
is a prompt file next to the frozen prompt (`<baseline>_earlier.md`), so it is versioned with it (§8).
"""

from pathlib import Path

from bench.agents.base import AgentTurn, Usage
from bench.config import Config
from bench.llm import LLMClient, Message


class BaselineAgent:
    name = "baseline"

    def __init__(self, client: LLMClient, config: Config, prompts: Path) -> None:
        self._client = client
        self._prompts = prompts
        self._version = config.prompts.baseline
        self._prompt = (prompts / f"{self._version}.md").read_text().strip()
        self._system = Message(role="system", content=self._prompt)
        self._earlier: list[Message] = []  # earlier sessions with this person
        self._history: list[Message] = []  # this session

    def start_session(self, user_id: str, session_no: int) -> None:
        self._earlier = [] if session_no == 1 else self._earlier + self._history
        self._history = []
        content = self._prompt
        if self._earlier:
            framing = (self._prompts / f"{self._version}_earlier.md").read_text()
            lines = [f"{'User' if m.role == 'user' else 'Assistant'}: {m.content}" for m in self._earlier]
            content += "\n\n" + framing.format(transcript="\n".join(lines)).strip()
        self._system = Message(role="system", content=content)

    def respond(self, user_message: str) -> AgentTurn:
        self._history.append(Message(role="user", content=user_message))
        result = self._client.complete("agent", [self._system, *self._history])
        self._history.append(Message(role="assistant", content=result.text))
        usage = Usage(tokens_in=result.tokens_in, tokens_out=result.tokens_out, latency_ms=result.latency_ms, calls=1)
        return AgentTurn(reply=result.text, usage=usage)

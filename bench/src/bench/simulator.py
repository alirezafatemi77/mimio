"""The user simulator: an LLM playing one persona, turn by turn (bench spec §6)."""

import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel

from bench.agents.base import Usage
from bench.llm import LLMClient, Message
from bench.personas import Persona

END_MARKER = "<<END>>"


def split_end_marker(raw: str) -> tuple[str, bool]:
    """Return the message without the end marker, and whether the simulator ended the session.

    Anything from the marker on is dropped: the prompt asks for the last message, then the marker.
    """
    if END_MARKER not in raw:
        return raw.strip(), False
    return raw.split(END_MARKER, 1)[0].strip(), True


NO_CALL = Usage(tokens_in=0, tokens_out=0, latency_ms=0, calls=0)


class SimTurn(BaseModel):
    text: str
    ended: bool
    usage: Usage = NO_CALL


Conversation = list[tuple[Literal["user", "agent"], str]]


class Simulator:
    """Plays one persona. Turn 1 is the opening, verbatim; later turns are one `user_sim` call each."""

    def __init__(self, client: LLMClient, persona: Persona, template: str, max_turns: int) -> None:
        self._client = client
        self._persona = persona
        self._template = template
        self._max_turns = max_turns

    def next_message(self, turn: int, conversation: Conversation) -> SimTurn:
        if turn == 1:
            return SimTurn(text=self._persona.opening[0], ended=False)
        system = Message(role="system", content=render_prompt(self._template, self._persona, turn, self._max_turns))
        # Roles are flipped: the simulator's own messages are its "assistant" turns.
        flipped = [
            Message(role="assistant" if speaker == "user" else "user", content=text)
            for speaker, text in conversation
        ]
        result = self._client.complete("user_sim", [system, *flipped])
        text, ended = split_end_marker(result.text)
        usage = Usage(tokens_in=result.tokens_in, tokens_out=result.tokens_out, latency_ms=result.latency_ms, calls=1)
        return SimTurn(text=text, ended=ended, usage=usage)


def render_prompt(template: str, persona: Persona, turn: int, max_turns: int) -> str:
    """The simulator's system prompt for one turn (Appendix B)."""
    text = template.format(
        background=persona.background.strip(),
        presentation=persona.presentation.strip(),
        goal=persona.goal.strip(),
        style=persona.style.strip(),
        hidden_facts=_bullets(persona.hidden_facts) or "(none)",
        script=_bullets([f"When {rule.when}: {rule.do}" for rule in persona.script]) or "(none)",
        end_when="; or ".join(persona.end_when),
        session_note="",
        turn=turn,
        max_turns=max_turns,
    )
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _bullets(items: Sequence[str]) -> str:
    return "".join(f"\n- {item}" for item in items)

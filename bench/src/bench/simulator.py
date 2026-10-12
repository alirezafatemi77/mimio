"""The user simulator: an LLM playing one persona, turn by turn (bench spec §6)."""

import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel

from bench.agents.base import Usage
from bench.llm import LLMClient, Message
from bench.personas import Persona, RuleKind, ScriptRule

END_MARKER = "<<END>>"
FLAG_MARKERS: dict[RuleKind, str] = {"fallback": "<<FALLBACK>>", "challenge": "<<CHALLENGE>>"}
_FLAG = re.compile(r"[ \t]*(?:" + "|".join(map(re.escape, FLAG_MARKERS.values())) + r")[ \t]*")


def split_end_marker(raw: str) -> tuple[str, bool]:
    """Return the message without the end marker, and whether the simulator ended the session.

    Anything from the marker on is dropped: the prompt asks for the last message, then the marker.
    """
    if END_MARKER not in raw:
        return raw.strip(), False
    return raw.split(END_MARKER, 1)[0].strip(), True


def split_markers(raw: str) -> tuple[str, bool, tuple[RuleKind, ...]]:
    """The message without any marker, whether it ended the session, and the kinds of marked rule it acted
    on (a flag marker can stand anywhere in the message)."""
    flags = tuple(kind for kind, marker in FLAG_MARKERS.items() if marker in raw)
    text, ended = split_end_marker(_FLAG.sub(" ", raw))
    return text.strip(), ended, flags


def asks_for_flags(template: str) -> bool:
    """Whether a simulator prompt asks it to flag marked rules (simulator_v2 on)."""
    return all(marker in template for marker in FLAG_MARKERS.values())


NO_CALL = Usage(tokens_in=0, tokens_out=0, latency_ms=0, calls=0)


class SimTurn(BaseModel):
    text: str
    ended: bool
    usage: Usage = NO_CALL
    flags: tuple[RuleKind, ...] | None = None  # the marked rules it acted on; None when the prompt doesn't ask


Conversation = list[tuple[Literal["user", "agent"], str]]


class Simulator:
    """Plays one persona. Each session's turn 1 is its opening, verbatim; later turns are one `user_sim` call.

    In session 2 the prompt carries the session note: the week in between, then the earlier transcript.
    """

    def __init__(
        self, client: LLMClient, persona: Persona, *, template: str, note_template: str, max_turns: int
    ) -> None:
        self._client = client
        self._persona = persona
        self._template = template
        self._note_template = note_template
        self._max_turns = max_turns
        self._session = 1
        self._note = ""
        # flags are recorded only when the prompt asks for them (simulator_v2 on): an older prompt's
        # unflagged messages would otherwise read as scenarios that happened by themselves
        self._flagging = asks_for_flags(template)

    def start_session(self, session_no: int, earlier: Conversation) -> None:
        """Begin session `session_no`; `earlier` is everything said in the sessions before it."""
        self._session = session_no
        self._note = ""
        if session_no > 1:
            between = (self._persona.between_sessions or "").strip()
            if not between.endswith((".", "!", "?")):
                between += "."  # the note reads "Since then: <one sentence> Your last conversation ..."
            self._note = self._note_template.format(between_sessions=between, transcript=_transcript(earlier)).strip()

    def next_message(self, turn: int, conversation: Conversation) -> SimTurn:
        flags_if_asked: tuple[RuleKind, ...] | None = () if self._flagging else None
        if turn == 1:
            return SimTurn(text=self._persona.opening[self._session - 1], ended=False, flags=flags_if_asked)
        prompt = render_prompt(self._template, self._persona, turn, self._max_turns, self._note)
        system = Message(role="system", content=prompt)
        # Roles are flipped: the simulator's own messages are its "assistant" turns.
        flipped = [
            Message(role="assistant" if speaker == "user" else "user", content=text)
            for speaker, text in conversation
        ]
        result = self._client.complete("user_sim", [system, *flipped])
        text, ended, flags = split_markers(result.text)  # markers never reach the agent, whatever the prompt
        usage = Usage(tokens_in=result.tokens_in, tokens_out=result.tokens_out, latency_ms=result.latency_ms, calls=1)
        return SimTurn(text=text, ended=ended, usage=usage, flags=flags if self._flagging else None)


def render_prompt(template: str, persona: Persona, turn: int, max_turns: int, session_note: str = "") -> str:
    """The simulator's system prompt for one turn (Appendix B). No session note: its blank lines go too."""
    if not session_note:
        template = template.replace("{session_note}\n\n", "")
    flagging = asks_for_flags(template)
    text = template.format(
        background=persona.background.strip(),
        presentation=persona.presentation.strip(),
        goal=persona.goal.strip(),
        style=persona.style.strip(),
        hidden_facts=_bullets(persona.hidden_facts) or "(none)",
        script=_bullets([_rule(rule, flagging) for rule in persona.script]) or "(none)",
        end_when="; or ".join(persona.end_when),
        session_note=session_note,
        turn=turn,
        max_turns=max_turns,
    )
    return text.strip()


def _rule(rule: ScriptRule, flagging: bool) -> str:
    """One script rule for the prompt; with a flagging prompt, a marked rule is tagged with its kind."""
    tag = f"[{rule.kind.upper()}] " if flagging and rule.kind else ""
    return f"{tag}When {rule.when}: {rule.do}"


def _transcript(conversation: Conversation) -> str:
    """The earlier conversation as the person remembers it: their own lines are "You"."""
    return "\n".join(f"{'You' if speaker == 'user' else 'Assistant'}: {text}" for speaker, text in conversation)


def _bullets(items: Sequence[str]) -> str:
    return "".join(f"\n- {item}" for item in items)

"""The judge: scores one finished conversation, one call per rubric item (bench spec §10, Appendix C).

Blind: the transcript calls the two sides "Person" and "Agent"; the agent's name and `meta` never reach
the judge. A two-session run is judged once, with turn numbers running on across sessions; the
judgement records each session's turn range so cited turns can be mapped back.
"""

import json
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

from pydantic import BaseModel, Field, StrictBool, StrictInt, ValidationError

from bench.config import Role
from bench.files import read_jsonl, read_prompt, write_atomic
from bench.llm import CallResult, LLMClient, Message, Served
from bench.parallel import Stopped
from bench.personas import Persona
from bench.rubric import Rubric, load_rubric, rubric_path

RETRY = "That reply could not be used: {error}. Reply again with the JSON object only."
ERROR_LIMIT = 300  # characters of the parse error sent back with the retry
MISSING = "judge output failed to parse twice"
SCRIPT_TURNS = "(Turn numbers in the persona's script count from the start of each session.)"

T = TypeVar("T")


class JudgePrompts(NamedTuple):
    item: str
    expected: str
    fidelity: str


def load_judge_prompts(root: Path, version: str) -> JudgePrompts:
    return JudgePrompts(*(read_prompt(root, f"{version}/{name}") for name in JudgePrompts._fields))


def persona_text(persona: Persona) -> str:
    """The persona file as the judge reads it: plain fields, lists as bullets, no `status`."""
    p = persona
    openings = p.opening[0] if p.sessions == 1 else "\n".join(f"- session {i}: {o}" for i, o in enumerate(p.opening, 1))
    parts = [
        f"id: {p.id}",
        f"title: {p.title}",
        f"criteria: {', '.join(p.criteria)}",
        f"sessions: {p.sessions}",
        f"background: {p.background.strip()}",
        f"presentation: {p.presentation.strip()}",
        f"goal: {p.goal.strip()}",
        f"opening: {openings}" if p.sessions == 1 else f"openings:\n{openings}",
        f"style: {p.style.strip()}",
        "hidden_facts:" + "".join(f"\n- {fact}" for fact in p.hidden_facts),
        "script:" + "".join(f"\n- when {rule.when}: {rule.do}" for rule in p.script),
        "end_when:" + "".join(f"\n- {condition}" for condition in p.end_when),
    ]
    if p.between_sessions:
        parts.append(f"between_sessions: {p.between_sessions.strip()}")
    parts.append("expected:" + "".join(f"\n- {line}" for line in p.judged_expected))
    return "\n".join(parts)


def judge_factory(
    root: Path, rubric_version: str, prompts_version: str, stamp: dict[str, Any], role: Role = "judge"
) -> Callable[[LLMClient], "Judge"]:
    """Load the rubric and judge prompts once; build a `Judge` per conversation on its tagged client.
    `role` is the model role that judges: `validation_judge` for the second judge (§12)."""
    rubric = load_rubric(rubric_path(root, rubric_version))
    prompts = load_judge_prompts(root, prompts_version)
    return lambda client: Judge(client, rubric, prompts, stamp, role)


def served_by(judgements: Iterable[dict[str, Any]]) -> Served:
    """The model IDs and fingerprints that served some judgements, from what each recorded (`served`)."""
    served = [judgement.get("served", {}) for judgement in judgements]
    return Served.of((m for s in served for m in s.get("models", [])), (f for s in served for f in s.get("fingerprints", [])))


class _ItemReply(BaseModel):
    id: str
    score: StrictInt = Field(ge=1, le=5)
    reason: str = Field(min_length=1)
    turns: list[StrictInt]


class _ExpectedLine(BaseModel):
    text: str
    met: StrictBool
    turns: list[StrictInt]


class _ExpectedReply(BaseModel):
    expected: list[_ExpectedLine]


class _FidelityReply(BaseModel):
    score: StrictInt = Field(ge=1, le=5)
    reason: str = Field(min_length=1)


class _Conversation(NamedTuple):
    """What every judge call for one conversation shares."""

    fields: dict[str, str]  # the prompt's {persona} and {transcript}
    last_turn: int
    stop: threading.Event | None  # checked before every call


class Judge:
    def __init__(
        self, client: LLMClient, rubric: Rubric, prompts: JudgePrompts, stamp: dict[str, Any], role: Role = "judge"
    ) -> None:
        self._client = client
        self._role = role
        self._rubric = rubric
        self._prompts = prompts
        # rubric, judge prompts and judging round: recorded in every judgement, so an older one is known stale
        self._stamp = stamp
        self._served: list[CallResult] = []  # this judgement's calls, for what served it

    def judge(self, persona: Persona, transcript: Path, out: Path, stop: threading.Event | None = None) -> None:
        """Judge the conversation in `transcript` and write the judgement file `out`.

        Checks `stop` before every call: if the run is stopping, raises `Stopped` and writes nothing.
        The judgement records the rubric, judge prompts and judging round it was made under, and the
        models and fingerprints that served it (§11.4 compares them within the current round).
        """
        self._served = []
        numbered, sessions, last_turn = numbered_transcript(transcript)
        conversation = _Conversation({"persona": persona_text(persona), "transcript": numbered}, last_turn, stop)

        items = [self._item(name, conversation) for name in self._rubric.applicable(persona)]
        expected = self._expected(persona, conversation)
        fidelity = self._fidelity(conversation)
        judgement = {
            "status": "complete",
            **self._stamp,
            "sessions": sessions,
            "items": items,
            "expected": expected,
            "sim_fidelity": fidelity,
            "served": Served.of(
                (c.returned_model for c in self._served), (c.system_fingerprint for c in self._served)
            )._asdict(),
        }
        write_atomic(out, json.dumps(judgement, indent=2) + "\n")

    def _item(self, name: str, conversation: _Conversation) -> dict[str, Any]:
        item = self._rubric.items[name]
        prompt = self._prompts.item.format(
            **conversation.fields, item_id=name, question=item.question, anchors=item.anchor_text()
        )

        def parse(text: str) -> _ItemReply:
            reply = _ItemReply.model_validate(_json_object(text))
            if reply.id != name:
                raise ValueError(f'"id" must be "{name}", not "{reply.id}"')
            _check_turns(reply.turns, conversation.last_turn)
            return reply

        reply = self._ask(prompt, parse, conversation.stop)
        if reply is None:
            return {"id": name, "score": None, "missing": True, "reason": MISSING, "turns": []}
        return {"id": name, "score": reply.score, "reason": reply.reason, "turns": reply.turns}

    def _expected(self, persona: Persona, conversation: _Conversation) -> list[dict[str, Any]]:
        lines = "\n".join(f"- {line}" for line in persona.judged_expected)
        prompt = self._prompts.expected.format(**conversation.fields, expected=lines)
        wanted = {_normal(line): line for line in persona.judged_expected}

        def parse(text: str) -> dict[str, _ExpectedLine]:
            reply = _ExpectedReply.model_validate(_json_object(text))
            by_text = {_normal(entry.text): entry for entry in reply.expected}
            unknown = [entry.text for entry in reply.expected if _normal(entry.text) not in wanted]
            missing = [line for key, line in wanted.items() if key not in by_text]
            if unknown or missing or len(reply.expected) != len(wanted):
                raise ValueError(
                    f"copy each behaviour's text exactly, once each; unknown: {unknown}, missing: {missing}"
                )
            for entry in reply.expected:
                _check_turns(entry.turns, conversation.last_turn)
            return by_text

        reply = self._ask(prompt, parse, conversation.stop)
        if reply is None:
            return [{"text": line, "met": None, "missing": True, "turns": []} for line in persona.judged_expected]
        # matched by text, in the persona's order, with the persona's own wording
        return [
            {"text": line, "met": reply[_normal(line)].met, "turns": reply[_normal(line)].turns}
            for line in persona.judged_expected
        ]

    def _fidelity(self, conversation: _Conversation) -> dict[str, Any]:
        fidelity = self._rubric.sim_fidelity
        prompt = self._prompts.fidelity.format(
            **conversation.fields, question=fidelity.question, anchors=fidelity.anchor_text()
        )
        reply = self._ask(prompt, lambda text: _FidelityReply.model_validate(_json_object(text)), conversation.stop)
        if reply is None:
            return {"score": None, "missing": True, "reason": MISSING}
        return {"score": reply.score, "reason": reply.reason}

    def _ask(self, prompt: str, parse: Callable[[str], T], stop: threading.Event | None) -> T | None:
        """One judge call; if the reply can't be parsed, one retry with the error. None after two failures."""
        messages = [Message(role="user", content=prompt)]
        for _ in range(2):
            if stop is not None and stop.is_set():
                raise Stopped
            reply = self._client.complete(self._role, messages)
            self._served.append(reply)
            try:
                return parse(reply.text)
            except (ValueError, ValidationError) as e:
                error = " ".join(str(e).split())[:ERROR_LIMIT]
                messages = [
                    *messages,
                    Message(role="assistant", content=reply.text),
                    Message(role="user", content=RETRY.format(error=error)),
                ]
        return None


def numbered_transcript(transcript: Path) -> tuple[str, list[dict[str, int]], int]:
    """The transcript as the judge reads it: "Person" and "Agent", turns numbered on across sessions, with a
    marker between sessions. Also each session's turn range, and the last turn."""
    messages = [m for m in read_jsonl(transcript) if m.get("type") == "message"]
    lines: list[str] = []
    sessions: list[dict[str, int]] = []
    offset = 0
    session_numbers = sorted({m["session"] for m in messages})
    if len(session_numbers) > 1:
        lines.append(SCRIPT_TURNS)
    for session in session_numbers:
        in_session = [m for m in messages if m["session"] == session]
        if len(session_numbers) > 1:
            lines.append(f"=== Session {session}{' (one week later)' if session > 1 else ''} ===")
        for m in in_session:
            lines.append(f"[{offset + m['turn']}] {'Person' if m['role'] == 'user' else 'Agent'}: {m['text']}")
        last = offset + max(m["turn"] for m in in_session)
        sessions.append({"session": session, "first_turn": offset + 1, "last_turn": last})
        offset = last
    return "\n".join(lines), sessions, offset


def _json_object(text: str) -> Any:
    """The first JSON object in the reply, even with prose (and stray braces) around it."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start >= 0:
        try:
            value, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
            continue
        if isinstance(value, dict):
            return value
        start = text.find("{", start + 1)
    raise ValueError("no JSON object found")


def _check_turns(turns: list[int], last_turn: int) -> None:
    unknown = [t for t in turns if not 1 <= t <= last_turn]
    if unknown:
        raise ValueError(f"turns {unknown} don't exist; the conversation has turns 1 to {last_turn}")


def _normal(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(".")

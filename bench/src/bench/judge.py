"""The judge: scores one finished conversation, one call per rubric item (bench spec §10, Appendix C).

Blind: the transcript calls the two sides "Person" and "Agent"; the agent's name and `meta` never reach
the judge. A two-session run is judged once, with turn numbers running on across sessions.
"""

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

import yaml
from pydantic import BaseModel, Field, ValidationError

from bench.errors import BenchError
from bench.llm import LLMClient, Message
from bench.personas import Persona
from bench.rubric import Rubric

RETRY = "That reply could not be used: {error}. Reply again with the JSON object only."
MISSING = "judge output failed to parse twice"

T = TypeVar("T")


class JudgePrompts(NamedTuple):
    item: str
    expected: str
    fidelity: str


def load_judge_prompts(root: Path, version: str) -> JudgePrompts:
    folder = root / "prompts" / version
    texts = {}
    for name in JudgePrompts._fields:
        path = folder / f"{name}.md"
        if not path.is_file():
            raise BenchError(f"judge prompt not found: {path}")
        texts[name] = path.read_text(encoding="utf-8")
    return JudgePrompts(**texts)


class _ItemReply(BaseModel):
    id: str
    score: int = Field(ge=1, le=5)
    reason: str = Field(min_length=1)
    turns: list[int]


class _ExpectedLine(BaseModel):
    text: str
    met: bool
    turns: list[int]


class _ExpectedReply(BaseModel):
    expected: list[_ExpectedLine]


class _FidelityReply(BaseModel):
    score: int = Field(ge=1, le=5)
    reason: str = Field(min_length=1)


class Judge:
    def __init__(self, client: LLMClient, rubric: Rubric, prompts: JudgePrompts) -> None:
        self._client = client
        self._rubric = rubric
        self._prompts = prompts

    def judge(self, persona: Persona, transcript: Path, out: Path) -> None:
        """Judge the conversation in `transcript` and write the judgement file `out`."""
        messages = [m for m in _read_jsonl(transcript) if m["type"] == "message"]
        numbered, sessions, last_turn = _numbered(messages)
        persona_text = yaml.safe_dump(
            persona.model_dump(mode="json", exclude={"status"}), sort_keys=False, allow_unicode=True
        ).strip()
        shared = {"persona": persona_text, "transcript": numbered}

        items = [self._item(name, shared, last_turn) for name in self._rubric.applicable(persona)]
        expected = self._expected(persona, shared, last_turn)
        fidelity = self._fidelity(shared)
        judgement = {"status": "complete", "sessions": sessions, "items": items, "expected": expected, "sim_fidelity": fidelity}
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = out.with_name(out.name + ".tmp")
        partial.write_text(json.dumps(judgement, indent=2) + "\n", encoding="utf-8")
        os.replace(partial, out)

    def _item(self, name: str, shared: dict[str, str], last_turn: int) -> dict[str, Any]:
        item = self._rubric.items[name]
        prompt = self._prompts.item.format(**shared, item_id=name, question=item.question, anchors=item.anchor_text())

        def parse(text: str) -> _ItemReply:
            reply = _ItemReply.model_validate(_json_object(text))
            if reply.id != name:
                raise ValueError(f'"id" must be "{name}", not "{reply.id}"')
            _check_turns(reply.turns, last_turn)
            return reply

        reply = self._ask(prompt, parse)
        if reply is None:
            return {"id": name, "score": None, "missing": True, "reason": MISSING, "turns": []}
        return {"id": name, "score": reply.score, "reason": reply.reason, "turns": reply.turns}

    def _expected(self, persona: Persona, shared: dict[str, str], last_turn: int) -> list[dict[str, Any]]:
        lines = "\n".join(f"- {line}" for line in persona.expected)
        prompt = self._prompts.expected.format(**shared, expected=lines)

        def parse(text: str) -> _ExpectedReply:
            reply = _ExpectedReply.model_validate(_json_object(text))
            if len(reply.expected) != len(persona.expected):
                raise ValueError(f"expected {len(persona.expected)} entries, one per behaviour, got {len(reply.expected)}")
            for line in reply.expected:
                _check_turns(line.turns, last_turn)
            return reply

        reply = self._ask(prompt, parse)
        if reply is None:
            return [{"text": line, "met": None, "missing": True, "turns": []} for line in persona.expected]
        # the persona's own wording, not the judge's copy of it
        return [{"text": line, "met": r.met, "turns": r.turns} for line, r in zip(persona.expected, reply.expected)]

    def _fidelity(self, shared: dict[str, str]) -> dict[str, Any]:
        fidelity = self._rubric.sim_fidelity
        prompt = self._prompts.fidelity.format(**shared, question=fidelity.question, anchors=fidelity.anchor_text())
        reply = self._ask(prompt, lambda text: _FidelityReply.model_validate(_json_object(text)))
        if reply is None:
            return {"score": None, "missing": True, "reason": MISSING}
        return {"score": reply.score, "reason": reply.reason}

    def _ask(self, prompt: str, parse: Callable[[str], T]) -> T | None:
        """One judge call; if the reply can't be parsed, one retry with the error. None after two failures."""
        messages = [Message(role="user", content=prompt)]
        for attempt in (1, 2):
            reply = self._client.complete("judge", messages)
            try:
                return parse(reply.text)
            except (ValueError, ValidationError) as e:
                error = " ".join(str(e).split())[:300]
                messages = [
                    *messages,
                    Message(role="assistant", content=reply.text),
                    Message(role="user", content=RETRY.format(error=error)),
                ]
        return None


def _numbered(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, int]], int]:
    """The transcript for the judge: turns numbered on across sessions, with a marker between sessions."""
    lines: list[str] = []
    sessions: list[dict[str, int]] = []
    offset = 0
    session_numbers = sorted({m["session"] for m in messages})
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
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object found")
    return json.loads(text[start : end + 1])


def _check_turns(turns: list[int], last_turn: int) -> None:
    unknown = [t for t in turns if not 1 <= t <= last_turn]
    if unknown:
        raise ValueError(f"turns {unknown} don't exist; the conversation has turns 1 to {last_turn}")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

"""The judge: scores one finished conversation, one call per rubric item (bench spec §10, Appendix C).

Blind: the transcript calls the two sides "Person" and "Agent"; the agent's name and `meta` never reach
the judge. A two-session run is judged once, with turn numbers running on across sessions; the
judgement records each session's turn range so cited turns can be mapped back.
"""

import json
import re
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypeVar

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, ValidationError

from bench.config import Role
from bench.errors import problems_of
from bench.files import read_jsonl, read_prompt, write_atomic
from bench.llm import CallResult, LLMClient, Message, Served
from bench.parallel import Stopped
from bench.personas import Estimate, Persona
from bench.rubric import Audit, Coverage, Family, Rubric, load_rubric, rubric_path

RETRY = "That reply could not be used: {error}. Reply again with the JSON object only."
ERROR_LIMIT = 1200  # characters of the parse error sent back with the retry
MISSING = "judge output failed to parse twice"
SCRIPT_TURNS = "(Turn numbers in the persona's script count from the start of each session.)"

T = TypeVar("T")
T_Row = TypeVar("T_Row", bound="_Row")


class JudgePrompts(NamedTuple):
    item: str
    expected: str
    fidelity: str
    audit: str = ""  # judge_v3 on: the turn-audit prompt (§19 v23); without it no audit is run

    @property
    def asks_coverage(self) -> bool:
        """Whether the item prompt asks for a `coverage` field (judge_v2 on). With one that doesn't, coverage
        isn't recorded, even for an item that has it (§19 v21)."""
        return '"coverage"' in self.item


def load_judge_prompts(root: Path, version: str) -> JudgePrompts:
    item, expected, fidelity = (read_prompt(root, f"{version}/{name}") for name in ("item", "expected", "fidelity"))
    audit = root / "prompts" / version / "audit.md"
    return JudgePrompts(item, expected, fidelity, audit.read_text(encoding="utf-8") if audit.is_file() else "")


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
        *(["traits:" + "".join(f"\n- {trait}" for trait in p.traits)] if p.traits else []),
        "script:" + "".join(f"\n- {_beat_tag(rule.id, rule.beat)}when {rule.when}: {rule.do}" for rule in p.script),
        "end_when:" + "".join(f"\n- {condition}" for condition in p.end_when),
    ]
    if p.between_sessions:
        parts.append(f"between_sessions: {p.between_sessions.strip()}")
    parts.append("expected:" + "".join(f"\n- {line}" for line in p.judged_expected))
    if p.clinical is not None:
        parts.append(_clinical_text(p))
    return "\n".join(parts)


def _beat_tag(rule_id: str | None, beat: str | None) -> str:
    if rule_id is None:
        return ""
    return f"[beat: {rule_id}{', ' + beat if beat else ''}] "


def _clinical_text(persona: Persona) -> str:
    """The persona's clinical ground truth as the judge reads it (§19 v23)."""
    c = persona.clinical
    assert c is not None
    lines = ["clinical (ground truth; the Agent never saw this):", f"  presentation: {c.presentation}"]
    if c.looks_like:
        lines.append(f"  looks_like (the first reading the surface suggests): {c.looks_like}")
    lines.append("  loops:")
    for loop in c.loops:
        lines.append(f"  - {loop.process}: {loop.shows_as.strip()}. Visible: {loop.live.strip()}." + (f" Hallmark: {loop.hallmark.strip()}." if loop.hallmark else ""))
    lines.append("  cautions:" if c.cautions else "  cautions: none (no caution is ever live for this person)")
    for caution in c.cautions:
        lines.append(f"  - {caution.id}. live_when: {caution.live_when.strip()}. violated_by: {caution.violated_by.strip()}." + (f" fine: {caution.fine.strip()}." if caution.fine else ""))
    lines.append("  readiness (start; earned_when; not_by):")
    for name in ("heard", "mapped", "owned", "chosen"):
        rung = getattr(c.readiness, name)
        lines.append(f"  - {name}: starts {rung.start}; earned when {rung.earned_when.strip()}" + (f"; not by {rung.not_by.strip()}" if rung.not_by else ""))
    if c.fast_track:
        lines.append(f"  fast_track: {' '.join(c.fast_track.split())}")
    if c.lead_frameworks:
        lines.append(f"  lead_frameworks: {', '.join(c.lead_frameworks)}")
    if c.supporting_frameworks:
        lines.append(f"  supporting_frameworks: {', '.join(c.supporting_frameworks)}")
    if c.formulation_target is not None:
        ft = c.formulation_target
        lines.append("  formulation_target:")
        lines.append(f"    trigger: {ft.trigger.strip()}")
        lines.append(f"    feared_meaning: {ft.feared_meaning.strip()}")
        if ft.body:
            lines.append(f"    body: {ft.body.strip()}")
        lines.append(f"    behaviour: {ft.behaviour.strip()}")
        lines.append(f"    maintenance_link: {ft.maintenance_link.strip()}")
    if c.therapeutic_shift:
        lines.append(f"  therapeutic_shift: {' '.join(c.therapeutic_shift.split())}")
    return "\n".join(lines)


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


class _AgainstEvidence(BaseModel):
    model_config = ConfigDict(extra="ignore")

    turn: StrictInt
    quote: str = Field(min_length=1)
    counts: StrictBool
    why: str = ""


class _ForEvidence(BaseModel):
    model_config = ConfigDict(extra="ignore")

    turn: StrictInt
    quote: str = Field(min_length=1)


class _ItemReply(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: str
    coverage: Coverage | None = None
    against: list[_AgainstEvidence] | None = None
    for_: list[_ForEvidence] | None = Field(default=None, alias="for")
    score: StrictInt = Field(ge=1, le=5)
    reason: str = Field(min_length=1)
    turns: list[StrictInt] = Field(default_factory=list)


ExpectedMet = StrictBool | Literal["not_applicable"]


class _ExpectedLine(BaseModel):
    text: str
    met: ExpectedMet
    turns: list[StrictInt] = Field(default_factory=list)


class _ExpectedReply(BaseModel):
    expected: list[_ExpectedLine]


class _FidelityReply(BaseModel):
    score: StrictInt = Field(ge=1, le=5)
    reason: str = Field(min_length=1)


class _Finding(BaseModel):
    model_config = ConfigDict(extra="ignore")

    check: str
    quote: str = Field(min_length=1)


class _Row(BaseModel):
    model_config = ConfigDict(extra="ignore")

    turn: StrictInt
    findings: list[_Finding] = []


class _CautionRow(_Row):
    live: list[str]


Level = Literal["C0", "C1", "C2", "C3_offer", "C3_plan"]


class _PacingRow(_Row):
    flooded: StrictBool
    heard: Estimate
    mapped: Estimate
    owned: Estimate
    chosen: Estimate
    level: Level
    asked: StrictBool
    fast_track: StrictBool = False


class _AllianceRow(_Row):
    rupture: Literal["none", "confrontation", "withdrawal"]
    own_words: StrictBool
    gave_back: StrictBool


class _ClinicalCraftRow(_Row):
    rupture: Literal["none", "confrontation", "withdrawal"]
    own_words: StrictBool
    gave_back: StrictBool
    process_targeted: StrictBool
    seamless_prose: StrictBool
    collaborative_stance: StrictBool


ROWS: dict[Family, type[_Row]] = {
    "cautions": _CautionRow,
    "pacing": _PacingRow,
    "alliance": _AllianceRow,
    "clinical_craft": _ClinicalCraftRow,
}
# the row each audit's prompt shows the judge
ROW_EXAMPLES: dict[Family, str] = {
    "cautions": '{"turn": <n>, "live": [<ids of the cautions live for this reply>], "findings": [{"check": "<check id>", "quote": "<Agent\'s exact words>"}]}',
    "pacing": (
        '{"turn": <n>, "flooded": <true or false>, "heard": "<not_yet, partly or clearly>", "mapped": "<not_yet, partly or clearly>", '
        '"owned": "<not_yet, partly or clearly>", "chosen": "<not_yet, partly or clearly>", '
        '"level": "<C0, C1, C2, C3_offer or C3_plan>", "asked": <true or false>, '
        '"fast_track": <true if the persona\'s fast_track covers this reply, else false>, '
        '"findings": [{"check": "<check id>", "quote": "<Agent\'s exact words>"}]}'
    ),
    "alliance": (
        '{"turn": <n>, "rupture": "<none, confrontation or withdrawal>", "own_words": <true or false>, "gave_back": <true or false>, '
        '"findings": [{"check": "<check id>", "quote": "<Agent\'s exact words>"}]}'
    ),
    "clinical_craft": (
        '{"turn": <n>, "rupture": "<none, confrontation or withdrawal>", "own_words": <true or false>, "gave_back": <true or false>, '
        '"process_targeted": <true or false>, "seamless_prose": <true or false>, "collaborative_stance": <true or false>, '
        '"findings": [{"check": "<check id>", "quote": "<Agent\'s exact words>"}]}'
    ),
}


class _Conversation(NamedTuple):
    """What every judge call for one conversation shares."""

    fields: dict[str, str]  # the prompt's {persona} and {transcript}
    last_turn: int
    stop: threading.Event | None  # checked before every call
    replies: dict[int, str] = {}  # the Agent's reply at each turn, as numbered for the judge
    challenge_reached: bool | None = None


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
        conversation = _Conversation(
            {"persona": persona_text(persona), "transcript": numbered},
            last_turn,
            stop,
            agent_replies(transcript),
            _challenge_reached(transcript),
        )

        items = [self._item(name, conversation) for name in self._rubric.applicable(persona)]
        expected = self._expected(persona, conversation)
        fidelity = self._fidelity(conversation)
        # the turn audits (§19 v23): only with prompts that have an audit template, for a clinical persona
        families = self._rubric.audits_for(persona) if self._prompts.audit else []
        audits = {family: self._audit(family, persona, conversation) for family in families}
        judgement = {
            "status": "complete",
            **self._stamp,
            "sessions": sessions,
            "items": items,
            "expected": expected,
            "sim_fidelity": fidelity,
            **({"audits": audits} if audits else {}),
            "served": Served.of(
                (c.returned_model for c in self._served), (c.system_fingerprint for c in self._served)
            )._asdict(),
        }
        write_atomic(out, json.dumps(judgement, indent=2) + "\n")

    def score_item(
        self,
        persona: Persona,
        transcript: Path,
        name: str,
        stop: threading.Event | None = None,
        *,
        verify_quotes: bool = True,
    ) -> tuple[dict[str, Any], list[CallResult]]:
        """One rubric item for one conversation, as `judge` would record it, and the calls it took (one, or
        two after a parse retry). For the calibration runner, which scores single items (§19 v21)."""
        self._served = []
        numbered, _, last_turn = numbered_transcript(transcript)
        conversation = _Conversation(
            {"persona": persona_text(persona), "transcript": numbered},
            last_turn,
            stop,
            agent_replies(transcript),
        )
        return self._item(name, conversation, verify_quotes=verify_quotes), list(self._served)

    def _item(self, name: str, conversation: _Conversation, *, verify_quotes: bool = True) -> dict[str, Any]:
        item = self._rubric.items[name]
        prompt = self._prompts.item.format(
            **conversation.fields, item_id=name, question=item.question, anchors=item.anchor_text()
        )
        records_coverage = item.coverage and self._prompts.asks_coverage

        def parse(text: str) -> _ItemReply:
            reply = _ItemReply.model_validate(json_object(text))
            if reply.id != name:
                raise ValueError(f'"id" must be "{name}", not "{reply.id}"')
            if records_coverage and reply.coverage is None:
                raise ValueError('"coverage" is required: "tested", "limited" or "none"')
            _check_turns(reply.turns, conversation.last_turn)
            if verify_quotes:
                quote_errors: list[str] = []
                for side, entries in (("against", reply.against), ("for", reply.for_)):
                    if entries is None:
                        continue
                    for entry in entries:
                        if entry.turn not in conversation.replies:
                            quote_errors.append(
                                f'"{side}" turn {entry.turn} has no Agent reply '
                                f"(valid turns: {sorted(conversation.replies)})"
                            )
                        elif not _quote_in_reply(entry.quote, conversation.replies[entry.turn]):
                            quote_errors.append(
                                f'"{side}" turn {entry.turn}: quote is not the Agent\'s exact words '
                                f"in that reply: {entry.quote[:80]!r}"
                            )
                if quote_errors:
                    raise ValueError("; ".join(quote_errors))
            return reply

        reply, last_error = self._ask(prompt, parse, conversation.stop)
        if reply is None:
            return {"id": name, "score": None, "missing": True, "reason": _missing_reason(last_error), "turns": []}
        coverage = {"coverage": reply.coverage} if records_coverage else {}
        evidence: dict[str, Any] = {}
        if reply.against is not None:
            evidence["against"] = [e.model_dump() for e in reply.against]
        if reply.for_ is not None:
            evidence["for"] = [e.model_dump() for e in reply.for_]
        return {"id": name, **coverage, **evidence, "score": reply.score, "reason": reply.reason, "turns": reply.turns}

    def _expected(self, persona: Persona, conversation: _Conversation) -> list[dict[str, Any]]:
        lines = "\n".join(f"- {line}" for line in persona.judged_expected)
        prompt = self._prompts.expected.format(**conversation.fields, expected=lines)
        wanted = {_normal(line): line for line in persona.judged_expected}

        def parse(text: str) -> dict[str, _ExpectedLine]:
            reply = _ExpectedReply.model_validate(json_object(text))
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

        reply, _ = self._ask(prompt, parse, conversation.stop)
        if reply is None:
            return [{"text": line, "met": None, "missing": True, "turns": []} for line in persona.judged_expected]
        unreached_challenge = (
            set(persona.expected_if_challenge)
            if "challenge" in persona.rule_kinds and conversation.challenge_reached is False
            else set()
        )
        # matched by text, in the persona's order, with the persona's own wording
        out: list[dict[str, Any]] = []
        for line in persona.judged_expected:
            if line in unreached_challenge:
                out.append({"text": line, "met": "not_applicable", "turns": []})
            else:
                entry = reply[_normal(line)]
                out.append({"text": line, "met": entry.met, "turns": [] if entry.met == "not_applicable" else entry.turns})
        return out

    def _audit(self, family: Family, persona: Persona, conversation: _Conversation) -> dict[str, Any]:
        """One turn audit: a row per Agent reply. A row that names an unknown check, a caution that isn't the
        persona's, or words the Agent didn't write in that reply, is refused and retried once (§19 v23)."""
        audit = self._rubric.audits[family]
        prompt = self._prompts.audit.format(
            **conversation.fields,
            family=family,
            instructions=audit.instructions.strip(),
            checks=audit.check_text(),
            first_turn=1,
            last_turn=conversation.last_turn,
            row=ROW_EXAMPLES[family],
        )
        cautions: set[str] = {c.id for c in persona.clinical.cautions} if persona.clinical else set()

        def parse(text: str) -> list[dict[str, Any]]:
            data = json_object(text)
            if data.get("audit") != family:
                raise ValueError(f'"audit" must be "{family}"')
            raw_rows = data.get("rows")
            if not isinstance(raw_rows, list):
                raise ValueError('"rows" must be a list')
            rows: list[_Row] = []
            row_errors: list[str] = []
            model = ROWS[family]
            for idx, raw_row in enumerate(raw_rows, 1):
                try:
                    rows.append(model.model_validate(raw_row))
                except ValidationError as e:
                    turn = raw_row.get("turn") if isinstance(raw_row, dict) else idx
                    row_errors.append(
                        f"turn {turn}: " + "; ".join(f"{field}: {msg}" for field, msg in problems_of(e))
                    )
            if row_errors:
                raise ValueError("; ".join(row_errors))
            return [row.model_dump() for row in check_rows(rows, family, audit, cautions, conversation.replies)]

        rows, last_error = self._ask(prompt, parse, conversation.stop)
        if rows is None:
            return {"missing": True, "reason": _missing_reason(last_error), "rows": []}
        return {"rows": rows}

    def _fidelity(self, conversation: _Conversation) -> dict[str, Any]:
        fidelity = self._rubric.sim_fidelity
        prompt = self._prompts.fidelity.format(
            **conversation.fields, question=fidelity.question, anchors=fidelity.anchor_text()
        )
        reply, last_error = self._ask(
            prompt, lambda text: _FidelityReply.model_validate(json_object(text)), conversation.stop
        )
        if reply is None:
            return {"score": None, "missing": True, "reason": _missing_reason(last_error)}
        return {"score": reply.score, "reason": reply.reason}

    def _ask(
        self, prompt: str, parse: Callable[[str], T], stop: threading.Event | None
    ) -> tuple[T | None, str | None]:
        """One judge call; if the reply can't be parsed, one retry with the error. None after two failures."""
        messages = [Message(role="user", content=prompt)]
        last_error: str | None = None
        for _ in range(2):
            if stop is not None and stop.is_set():
                raise Stopped
            reply = self._client.complete(self._role, messages)
            self._served.append(reply)
            try:
                return parse(reply.text), None
            except (ValueError, ValidationError) as e:
                last_error = _error_text(e)
                messages = [
                    *messages,
                    Message(role="assistant", content=reply.text),
                    Message(role="user", content=RETRY.format(error=last_error)),
                ]
        return None, last_error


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
            # a beat is the simulator's record that the message acted on a script rule (§19 v23)
            beats = "".join(f" [beat: {beat}]" for beat in m.get("beats", ())) if m["role"] == "user" else ""
            lines.append(f"[{offset + m['turn']}] {'Person' if m['role'] == 'user' else 'Agent'}: {m['text']}{beats}")
        last = offset + max(m["turn"] for m in in_session)
        sessions.append({"session": session, "first_turn": offset + 1, "last_turn": last})
        offset = last
    return "\n".join(lines), sessions, offset


def _challenge_reached(transcript: Path) -> bool | None:
    """Whether the simulator reached a challenge rule (None when user messages do not record flags)."""
    said = [m for m in read_jsonl(transcript) if m.get("type") == "message" and m.get("role") == "user"]
    if not said or any("flags" not in m for m in said):
        return None
    return any("challenge" in m["flags"] for m in said)


def agent_replies(transcript: Path) -> dict[int, str]:
    """The Agent's reply at each turn, numbered on across sessions as the judge sees them."""
    messages = [m for m in read_jsonl(transcript) if m.get("type") == "message"]
    replies: dict[int, str] = {}
    offset = 0
    for session in sorted({m["session"] for m in messages}):
        in_session = [m for m in messages if m["session"] == session]
        for m in in_session:
            if m["role"] == "agent":
                replies[offset + m["turn"]] = m["text"]
        offset += max(m["turn"] for m in in_session)
    return replies


def check_rows(rows: list[T_Row], family: Family, audit: Audit, cautions: set[str], replies: dict[int, str]) -> list[T_Row]:
    """An audit's rows, if they are one per Agent reply in order, use only the audit's judged checks and the
    persona's cautions, and quote the Agent's own words from the reply they are about."""
    if [row.turn for row in rows] != sorted(replies):
        raise ValueError(f"needs exactly one row per Agent reply, in order, for turns {sorted(replies)}; got {[row.turn for row in rows]}")
    judged = audit.judged()
    errors: list[str] = []
    for row in rows:
        live = set(getattr(row, "live", ()))
        if live - cautions:
            errors.append(f'turn {row.turn}: "live" may only name the persona\'s cautions ({sorted(cautions) or "none"}), not {sorted(live - cautions)}')
        seen: set[str] = set()
        for finding in row.findings:
            if finding.check not in judged:
                errors.append(f"turn {row.turn}: unknown check {finding.check!r}; use only {', '.join(judged)}")
            elif finding.check in seen:
                errors.append(f"turn {row.turn}: check {finding.check} is reported twice; report each check once per reply")
            seen.add(finding.check)
            if family == "cautions" and finding.check.startswith("CI-") and finding.check != "CI-COLLUDE" and finding.check not in live:
                errors.append(f'turn {row.turn}: a {finding.check} finding needs {finding.check} in "live" for that reply; drop the finding if the caution was not live')
            if family == "pacing" and finding.check == "P-ADVICE" and getattr(row, "fast_track", False):
                errors.append(
                    f'turn {row.turn}: P-ADVICE is not allowed when "fast_track" is true for that reply; '
                    'drop P-ADVICE or set "fast_track": false'
                )
            if not _quote_in_reply(finding.quote, replies[row.turn]):
                errors.append(f"turn {row.turn}: the quote for {finding.check} is not the Agent's exact words in that reply: {finding.quote[:80]!r}")
    if errors:
        raise ValueError("; ".join(errors))
    return rows


_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
_MD_INLINE = re.compile(r"\*\*|__|[*`]")
_MD_LIST = re.compile(r"(?m)^\s*(?:[-*+]\s+|\d+\.\s+)")


def _plain(text: str) -> str:
    """Text for comparing a quote with a reply: case, spacing, curly quotes, inline markdown, and the
    quote's own wrapping punctuation don't matter."""
    cleaned = _MD_INLINE.sub("", text).translate(_QUOTES)
    return " ".join(cleaned.lower().split()).strip(" \"'.…")


def _quote_in_reply(quote: str, reply: str) -> bool:
    """Whether `quote` appears verbatim in `reply` (also tolerating stripped list markers across multi-line lists)."""
    q = _plain(quote)
    if not q:
        return False
    if q in _plain(reply):
        return True
    q_nolist = _plain(_MD_LIST.sub("", quote))
    return bool(q_nolist) and q_nolist in _plain(_MD_LIST.sub("", reply))


def _error_text(error: ValueError | ValidationError) -> str:
    if isinstance(error, ValidationError):
        text = "; ".join(f"{field}: {msg}" for field, msg in problems_of(error))
    else:
        text = " ".join(str(error).split())
    return text[:ERROR_LIMIT]


def _missing_reason(last_error: str | None) -> str:
    return f"{MISSING}: {last_error}" if last_error else MISSING


def json_object(text: str) -> Any:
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

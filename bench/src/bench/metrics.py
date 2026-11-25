"""Code metrics per conversation, and metrics.csv with one row per planned conversation (bench spec §10.3).

From the transcript (questions, reply length, turns, latency), the conversation's tagged lines in
calls.jsonl (tokens and cost by role, failed calls, retries) and its judgement (scores). No model calls.
Percentiles use the nearest rank, which is exact for the small samples here.
"""

import csv
import io
import math
import statistics
from pathlib import Path
from collections.abc import Sequence
from typing import Any, Literal, TypeVar

from bench.config import Role
from bench.files import read_json, read_jsonl, write_atomic
from bench.llm import RoleSpend, log_is_whole, read_logged_calls, sum_by_role
from bench.questions import question_count
from bench.rubric import coverage_key, load_rubric
from bench.scoring import Reply, score
from bench.run_folder import RunFolder, RunRecord, Slot

CONVERSATION_ROLES: tuple[Role, ...] = ("agent", "user_sim", "judge")  # the roles a conversation calls
Metrics = dict[Slot, dict[str, Any]]  # every planned conversation's metrics, from `conversation_metrics`
Number = TypeVar("Number", int, float)
# §19 v20: whether a persona's scenario happened by itself, only after a fallback rule, or not at all
Scenario = Literal["organic", "fallback", "not_reached"]
SCENARIOS: tuple[Scenario, ...] = ("organic", "fallback", "not_reached")
CODE_COLUMNS = [
    "status", "ended_by", "judgement_state", "user_turns", "agent_replies",
    "question_rate", "multi_question_rate", "max_consecutive_q",
    "reply_words_median", "reply_words_p90", "latency_ms_median", "latency_ms_p95",
    "reply_latency_ms_median", "notes_latency_ms_median",
    *[f"{role}_{field}" for role in CONVERSATION_ROLES for field in ("tokens_in", "tokens_out", "cost_usd")],
    "failed_calls", "retries", "missing_scores", "scenario", "fallback_turn",
]


def conversation_metrics(folder: RunFolder, record: RunRecord, slot: Slot) -> dict[str, Any]:
    """Every metric for one planned conversation. Judge scores only from a current judgement; else None.

    In a two-session run, `user_turns` counts both sessions and `ended_by` is how the last one ended.
    Judge tokens and cost include every judging round (the real spend). `retries` are the provider's;
    a judge parse retry shows as one more judge call.

    Usage comes from the conversation's tagged lines in calls.jsonl. A role with untagged lines (a log from
    before calls were tagged) can't be attributed from the log: agent and simulator usage then comes from
    the transcript, where each message records its call's tokens (priced at the run's prices); judge usage,
    failed calls and retries are left unknown (None). A damaged log (a line that can't be read, or lines
    lost: what spend recovery checks) may be missing any conversation's calls, so all of its usage, failed
    calls and retries are unknown. Never reported as zero.
    """
    state = folder.judgement_state(slot, record)
    metrics: dict[str, Any] = {"status": folder.conversation_status(slot), "judgement_state": state}
    if metrics["status"] == "not_started":
        return metrics | {"sim_fidelity": None, "expected_met": None, "expected_total": None, "scenario": None}

    lines = read_jsonl(folder.transcript(slot))
    messages = [m for m in lines if m.get("type") == "message"]
    replies = [m for m in messages if m["role"] == "agent"]
    questions = [question_count(m["text"]) for m in replies]
    words = [len(m["text"].split()) for m in replies]
    latencies = [m["latency_ms"] for m in replies]
    end = lines[-1] if lines and lines[-1].get("type") == "end" else {}
    metrics |= {
        "ended_by": end.get("ended_by"),
        "user_turns": sum(m["role"] == "user" for m in messages),
        "agent_replies": len(replies),
        "question_rate": _share(q >= 1 for q in questions),
        "multi_question_rate": _share(q >= 2 for q in questions),
        "max_consecutive_q": _longest_question_run(replies, questions),
        "reply_words_median": _median(words),
        "reply_words_p90": nearest_rank(words, 0.90) if words else None,
        "latency_ms_median": _median(latencies),
        "latency_ms_p95": nearest_rank(latencies, 0.95) if latencies else None,
        "reply_latency_ms_median": _median(_meta_ms(replies, "reply_latency_ms")),
        "notes_latency_ms_median": _median(_meta_ms(replies, "notes_latency_ms")),
        **_scenario(folder, record, slot, [m for m in messages if m["role"] == "user"]),
    }

    every_call = read_logged_calls(folder.calls_log)
    untagged = {call.role for call in every_call if call.conversation is None}
    damaged = not log_is_whole(folder.calls_log, folder.cost_file)
    calls = [call for call in every_call if call.conversation == slot.id]
    from_log = sum_by_role(calls)
    from_transcript = _transcript_usage(messages, record)
    for role in CONVERSATION_ROLES:
        usage = None if damaged else from_log[role] if role not in untagged else from_transcript.get(role)
        metrics[f"{role}_tokens_in"] = None if usage is None else usage.tokens_in
        metrics[f"{role}_tokens_out"] = None if usage is None else usage.tokens_out
        metrics[f"{role}_cost_usd"] = None if usage is None else round(usage.cost_usd, 10)
    metrics["failed_calls"] = None if damaged or untagged else sum(call.error is not None for call in calls)
    metrics["retries"] = None if damaged or untagged else sum(call.retries for call in calls)

    # scores, and the count of missing ones, only from a current judgement (a stale one is outdated)
    judgement = read_json(folder.judgement(slot)) if state == "current" else {}
    items = judgement.get("items", [])
    # lines that need the persona's challenge (or whose judge answer is not_applicable) aren't evidence (§19 v20)
    expected = [
        e for e in judgement.get("expected", [])
        if e["text"] not in metrics.get("untested_expected", ()) and e.get("met") != "not_applicable"
    ]
    fidelity = judgement.get("sim_fidelity", {})
    expected_missing = any(e.get("missing") for e in expected)
    for item in items:
        metrics[item["id"]] = item["score"]
        if "coverage" in item:
            metrics[coverage_key(item["id"])] = item["coverage"]  # §19 v21
    # §19 v23: the scores worked out from the turn audits, for a conversation that had them
    audits = judgement.get("audits", {})
    if audits:
        rubric = load_rubric(folder.rubric_file(record.config.rubric))
        card = score(rubric, judgement, _numbered_replies(messages))
        if card is not None and rubric.scoring is not None:
            metrics |= card.columns() | {
                "why_failed": "; ".join(card.why_failed(rubric.scoring)),
                "audit_findings": card.findings,
            }
    if any("beats" in m for m in messages):
        metrics["beats"] = " ".join(beat for m in messages if m["role"] == "user" for beat in m.get("beats", ()))
    metrics["sim_fidelity"] = fidelity.get("score")
    # missing is never zero (Appendix C): a failed expected-lines result leaves both counts blank
    metrics["expected_met"] = None if expected_missing or not expected else sum(e["met"] is True for e in expected)
    metrics["expected_total"] = None if expected_missing or not expected else len(expected)
    metrics["missed_expected"] = [e["text"] for e in expected if e.get("met") is False] if judgement else []
    metrics["sessions"] = judgement.get("sessions", []) if judgement else []
    metrics["missing_scores"] = (
        sum(bool(i.get("missing")) for i in items) + bool(fidelity.get("missing")) + expected_missing
        + sum(bool(a.get("missing")) for a in audits.values())
        if judgement
        else None
    )
    return metrics


def write_metrics(folder: RunFolder, record: RunRecord, rubric_file: Path) -> None:
    """metrics.csv: one row per planned conversation, with every code metric and the judge scores."""
    rubric = load_rubric(rubric_file)
    coverage = [coverage_key(name) for name in rubric.coverage_items()]
    derived = [*rubric.dimension_keys(), "why_failed", "beats"] if rubric.scoring else []  # §19 v23
    columns = ["agent", "persona", "run", *CODE_COLUMNS, *rubric.items, *coverage, *derived, "sim_fidelity", "expected_met", "expected_total"]
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for slot in record.planned():
        row = {"agent": slot.agent, "persona": slot.persona, "run": slot.run} | conversation_metrics(folder, record, slot)
        writer.writerow({k: "" if v is None else v for k, v in row.items()})
    write_atomic(folder.path / "metrics.csv", out.getvalue())


def _scenario(folder: RunFolder, record: RunRecord, slot: Slot, said: list[dict[str, Any]]) -> dict[str, Any]:
    """§19 v20, from the simulator's flags: whether the persona's scenario happened by itself (`organic`),
    only after a fallback rule pushed it (`fallback`, with the user turn that did, numbered on across
    sessions as the judge numbers them), or not at all (`not_reached`). A persona with no marked rules is
    `organic`. A `not_reached` conversation also lists what it left untested: the items the persona brings in
    by its criterion tags (never one scored on every conversation) and its `expected_if_challenge` lines. Unknown (None) when the
    transcript has no flags: its simulator prompt didn't ask for them."""
    if not said or any("flags" not in m for m in said):
        return {"scenario": None, "fallback_turn": None}
    persona = folder.personas([slot.persona])[slot.persona]  # the run's own copy
    fallback, challenge = (next((n for n, m in enumerate(said, 1) if kind in m["flags"]), None) for kind in ("fallback", "challenge"))
    if "challenge" in persona.rule_kinds and challenge is None:
        rubric = load_rubric(folder.rubric_file(record.config.rubric))
        untested = [name for name, item in rubric.items.items() if item.applies in persona.criteria]
        return {"scenario": "not_reached", "fallback_turn": None, "untested": untested, "untested_expected": persona.expected_if_challenge}
    if fallback is not None and (challenge is None or fallback <= challenge):
        return {"scenario": "fallback", "fallback_turn": fallback}
    return {"scenario": "organic", "fallback_turn": None}  # a later fallback didn't make it happen


def _numbered_replies(messages: list[dict[str, Any]]) -> list[Reply]:
    """The agent's replies with turns numbered on across sessions, as the judge numbers them."""
    replies = []
    offset = 0
    for session in sorted({m["session"] for m in messages}):
        in_session = [m for m in messages if m["session"] == session]
        replies += [Reply(offset + m["turn"], session, m["text"]) for m in in_session if m["role"] == "agent"]
        offset += max(m["turn"] for m in in_session)
    return replies


def _transcript_usage(messages: list[dict[str, Any]], record: RunRecord) -> dict[Role, RoleSpend]:
    """Agent and simulator usage from the transcript: each message records the tokens of its call(s)."""
    usage: dict[Role, RoleSpend] = {}
    speakers: tuple[tuple[Role, str], ...] = (("agent", "agent"), ("user_sim", "user"))
    for role, speaker in speakers:
        price = record.config.prices_usd_per_mtok.get(record.config.model_for(role))
        if price is None:
            continue  # no price: its cost can't be worked out, so leave it unknown
        spoken = [m for m in messages if m["role"] == speaker]
        tokens_in = sum(m.get("tokens_in", 0) for m in spoken)
        tokens_out = sum(m.get("tokens_out", 0) for m in spoken)
        usage[role] = RoleSpend(tokens_in=tokens_in, tokens_out=tokens_out, cost_usd=price.cost(tokens_in, tokens_out))
    return usage


def _meta_ms(replies: list[dict[str, Any]], key: str) -> list[int]:
    """Integer milliseconds stored under `meta[key]` (skipping None or booleans)."""
    values = []
    for reply in replies:
        meta = reply.get("meta")
        if isinstance(meta, dict):
            value = meta.get(key)
            if type(value) is int:
                values.append(value)
    return values


def _longest_question_run(replies: list[dict[str, Any]], questions: list[int]) -> int:
    """The longest run of consecutive agent replies with a question; a new session starts a new run."""
    best = run = 0
    session = None
    for reply, count in zip(replies, questions):
        if reply["session"] != session:
            session, run = reply["session"], 0
        run = run + 1 if count else 0
        best = max(best, run)
    return best


def _share(flags: Any) -> float | None:
    values = list(flags)
    return round(sum(values) / len(values), 4) if values else None


def _median(values: list[int]) -> float | None:
    return statistics.median(values) if values else None


def nearest_rank(values: Sequence[Number], q: float) -> Number:
    """The nearest-rank percentile of one or more values. `q * n` is rounded first, so a q worked out
    as 1 − 0.05 still picks rank 1900 of 2000, not 1901."""
    ordered = sorted(values)
    return ordered[max(1, math.ceil(round(q * len(ordered), 9))) - 1]

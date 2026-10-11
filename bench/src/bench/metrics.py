"""Code metrics per conversation, and metrics.csv with one row per planned conversation (bench spec §10.3).

From the transcript (questions, reply length, turns, latency), the conversation's tagged lines in
calls.jsonl (tokens and cost by role, failed calls, retries) and its judgement (scores). No model calls.
Percentiles use the nearest rank, which is exact for the small samples here.
"""

import csv
import io
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from bench.config import Role
from bench.files import read_jsonl, write_atomic
from bench.llm import LoggedCall, RoleSpend, sum_by_role
from bench.questions import question_count
from bench.rubric import load_rubric
from bench.run_folder import RunFolder, RunRecord, Slot

CONVERSATION_ROLES: tuple[Role, ...] = ("agent", "user_sim", "judge")  # the roles a conversation calls
CODE_COLUMNS = [
    "status", "ended_by", "judgement_state", "user_turns", "agent_replies",
    "question_rate", "multi_question_rate", "max_consecutive_q",
    "reply_words_median", "reply_words_p90", "latency_ms_median", "latency_ms_p95",
    *[f"{role}_{field}" for role in CONVERSATION_ROLES for field in ("tokens_in", "tokens_out", "cost_usd")],
    "failed_calls", "retries", "missing_scores",
]


def conversation_metrics(folder: RunFolder, record: RunRecord, slot: Slot) -> dict[str, Any]:
    """Every metric for one planned conversation. Judge scores only from a current judgement; else None.

    In a two-session run, `user_turns` counts both sessions and `ended_by` is how the last one ended.
    Judge tokens and cost include every judging round (the real spend). `retries` are the provider's;
    a judge parse retry shows as one more judge call.

    Usage comes from the conversation's tagged lines in calls.jsonl. A role with untagged lines (a log from
    before calls were tagged) can't be attributed from the log: agent and simulator usage then comes from
    the transcript, where each message records its call's tokens (priced at the run's prices); judge usage,
    failed calls and retries are left unknown (None). Never reported as zero.
    """
    state = folder.judgement_state(slot, record)
    metrics: dict[str, Any] = {"status": folder.conversation_status(slot), "judgement_state": state}
    if metrics["status"] == "not_started":
        return metrics | {"sim_fidelity": None, "expected_met": None, "expected_total": None}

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
        "reply_words_p90": _nearest_rank(words, 0.90),
        "latency_ms_median": _median(latencies),
        "latency_ms_p95": _nearest_rank(latencies, 0.95),
    }

    every_call = _logged_calls(folder)
    untagged = {call.role for call in every_call if call.conversation is None}
    calls = [call for call in every_call if call.conversation == slot.id]
    from_log = sum_by_role(calls)
    from_transcript = _transcript_usage(messages, record)
    for role in CONVERSATION_ROLES:
        usage = from_log[role] if role not in untagged else from_transcript.get(role)
        metrics[f"{role}_tokens_in"] = None if usage is None else usage.tokens_in
        metrics[f"{role}_tokens_out"] = None if usage is None else usage.tokens_out
        metrics[f"{role}_cost_usd"] = None if usage is None else round(usage.cost_usd, 10)
    metrics["failed_calls"] = None if untagged else sum(call.error is not None for call in calls)
    metrics["retries"] = None if untagged else sum(call.retries for call in calls)

    # scores, and the count of missing ones, only from a current judgement (a stale one is outdated)
    judgement = _json(folder.judgement(slot)) if state == "current" else {}
    items = judgement.get("items", [])
    expected = judgement.get("expected", [])
    fidelity = judgement.get("sim_fidelity", {})
    expected_missing = any(e.get("missing") for e in expected)
    for item in items:
        metrics[item["id"]] = item["score"]
    metrics["sim_fidelity"] = fidelity.get("score")
    # missing is never zero (Appendix C): a failed expected-lines result leaves both counts blank
    metrics["expected_met"] = None if expected_missing or not expected else sum(e["met"] is True for e in expected)
    metrics["expected_total"] = None if expected_missing or not expected else len(expected)
    metrics["missing_scores"] = (
        sum(bool(i.get("missing")) for i in items) + bool(fidelity.get("missing")) + expected_missing
        if judgement
        else None
    )
    return metrics


def write_metrics(folder: RunFolder, record: RunRecord, rubric_file: Path) -> None:
    """metrics.csv: one row per planned conversation, with every code metric and the judge scores."""
    items = list(load_rubric(rubric_file).items)
    columns = ["agent", "persona", "run", *CODE_COLUMNS, *items, "sim_fidelity", "expected_met", "expected_total"]
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for slot in record.planned():
        row = {"agent": slot.agent, "persona": slot.persona, "run": slot.run} | conversation_metrics(folder, record, slot)
        writer.writerow({k: "" if v is None else v for k, v in row.items()})
    write_atomic(folder.path / "metrics.csv", out.getvalue())


def write_metrics_after(folder: RunFolder, record: RunRecord, rubric_file: Path, finished: bool) -> None:
    """Write metrics.csv at the end of a command. If the command is already failing, a failure here only
    warns, so it can't hide the real error (`bench report` rebuilds the file later)."""
    try:
        write_metrics(folder, record, rubric_file)
    except Exception as e:
        if finished:
            raise
        print(f"bench: warning: couldn't write metrics.csv: {type(e).__name__}: {e}", file=sys.stderr)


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


def _nearest_rank(values: list[int], q: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(math.ceil(q * len(ordered)) - 1, 0)]


def _logged_calls(folder: RunFolder) -> list[LoggedCall]:
    calls = []
    for record in read_jsonl(folder.calls_log):
        try:
            calls.append(LoggedCall.model_validate(record))
        except ValidationError:
            continue  # not a call line this version understands; spend recovery is the strict reader
    return calls


def _json(path: Path) -> dict[str, Any]:
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data

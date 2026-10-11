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

from bench.config import ROLES
from bench.files import write_atomic
from bench.questions import question_count
from bench.rubric import load_rubric
from bench.run_folder import RunFolder, RunRecord, Slot

CODE_COLUMNS = [
    "status", "ended_by", "judged", "user_turns", "agent_replies",
    "question_rate", "multi_question_rate", "max_consecutive_q",
    "reply_words_median", "reply_words_p90", "latency_ms_median", "latency_ms_p95",
    *[f"{role}_{field}" for role in ("agent", "user_sim", "judge") for field in ("tokens_in", "tokens_out", "cost_usd")],
    "failed_calls", "retries", "missing_scores",
]


def conversation_metrics(folder: RunFolder, record: RunRecord, slot: Slot) -> dict[str, Any]:
    """Every metric for one planned conversation. Scores only from a current judgement; else None."""
    metrics: dict[str, Any] = {"status": folder.conversation_status(slot), "judged": folder.judgement_state(slot, record)}
    if metrics["status"] == "not_started":
        return metrics | {"sim_fidelity": None, "expected_met": None, "expected_total": None}

    lines = _jsonl(folder.transcript(slot))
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

    calls = [c for c in _jsonl(folder.calls_log) if c.get("conversation") == slot.id]
    for role in ROLES:
        if role == "validation_judge":
            continue
        mine = [c for c in calls if c["role"] == role and "error" not in c]
        metrics[f"{role}_tokens_in"] = sum(c["tokens_in"] for c in mine)
        metrics[f"{role}_tokens_out"] = sum(c["tokens_out"] for c in mine)
        metrics[f"{role}_cost_usd"] = round(sum(c["cost_usd"] for c in mine), 10)
    metrics["failed_calls"] = sum("error" in c for c in calls)
    metrics["retries"] = sum(c.get("retries", 0) for c in calls)

    judgement = _json(folder.judgement(slot)) if metrics["judged"] != "none" else {}
    items = judgement.get("items", [])
    expected = judgement.get("expected", [])
    fidelity = judgement.get("sim_fidelity", {})
    metrics["missing_scores"] = (
        sum(bool(i.get("missing")) for i in items) + bool(fidelity.get("missing")) + any(e.get("missing") for e in expected)
    ) if judgement else None
    current = metrics["judged"] == "current"  # a stale judgement's scores are outdated: left blank
    for item in items if current else []:
        metrics[item["id"]] = item["score"]
    metrics["sim_fidelity"] = fidelity.get("score") if current else None
    metrics["expected_met"] = sum(e.get("met") is True for e in expected) if current else None
    metrics["expected_total"] = len(expected) if current else None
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


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a half-written last line after a crash
    return rows


def _json(path: Path) -> dict[str, Any]:
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data

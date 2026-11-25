"""Code metrics and metrics.csv (§10.3): a hand-built run folder with values worked out by hand."""

import csv
import json
from pathlib import Path
from typing import Any

from bench.cli import main
from bench.config import load_config
from bench.llm import FakeProvider
from bench.metrics import conversation_metrics, write_metrics
from bench.run_folder import RunFolder, RunRecord, Slot
from conftest import CONFIG_TEMPLATE, good_judge, read_jsonl

BENCH = Path(__file__).parents[1]
SLOT = Slot("baseline", "p07_reassurance", 1)


def message(turn: int, role: str, text: str, latency_ms: int = 0) -> dict[str, Any]:
    return {"type": "message", "session": 1, "turn": turn, "role": role, "text": text, "latency_ms": latency_ms,
            "tokens_in": 0, "tokens_out": 0, "timestamp": "", "meta": {}}


def worked_example(tmp_path: Path) -> tuple[RunFolder, RunRecord]:
    root = tmp_path / "bench"
    (root / "runs").mkdir(parents=True)
    folder = RunFolder.create(root / "runs", "fixture")
    record = RunRecord(load_config(CONFIG_TEMPLATE).model_copy(), ["baseline"], ["p07_reassurance"])
    record = record._replace(config=record.config.model_copy(update={"run": record.config.run.model_copy(update={"runs_per_persona": 2})}))
    folder.write_record(record, "fixture")

    # Agent replies: questions 1, 2, 0, 1; words 5, 9, 5, 8; latency 100, 300, 200, 400 ms.
    lines = [
        message(1, "user", "can headaches be serious?"),
        message(1, "agent", "That sounds hard. What happened?", 100),
        message(2, "user", "they started last month"),
        message(2, "agent", "I see. When did it start? And how often?", 300),
        message(3, "user", "every day"),
        message(3, "agent", "Thanks for telling me that.", 200),
        message(4, "user", "ok thanks, bye"),
        message(4, "agent", "Would you like to try a breathing exercise?", 400),
        {"type": "end", "status": "complete", "ended_by": "simulator"},
    ]
    folder.transcript(SLOT).parent.mkdir(parents=True)
    folder.transcript(SLOT).write_text("".join(json.dumps(line) + "\n" for line in lines))

    calls = [
        *[{"role": "agent", "conversation": SLOT.id, "tokens_in": 100, "tokens_out": 10, "cost_usd": 0.001, "retries": 0}] * 4,
        *[{"role": "user_sim", "conversation": SLOT.id, "tokens_in": 50, "tokens_out": 5, "cost_usd": 0.0005, "retries": 1}] * 3,
        *[{"role": "judge", "conversation": SLOT.id, "tokens_in": 200, "tokens_out": 20, "cost_usd": 0.002, "retries": 0}] * 6,
        {"role": "judge", "conversation": SLOT.id, "requested_model": "x", "latency_ms": 5, "error": "RuntimeError: down"},
        {"role": "agent", "conversation": "baseline/p07_reassurance/run2", "tokens_in": 999, "tokens_out": 999, "cost_usd": 9.0, "retries": 0},
    ]
    folder.calls_log.write_text("".join(json.dumps(c) + "\n" for c in calls))

    judgement = {
        **record.judgement_stamp(),
        "status": "complete",
        "sessions": [{"session": 1, "first_turn": 1, "last_turn": 4}],
        "items": [
            {"id": "C3_specific", "score": 4, "reason": "r", "turns": [1]},
            {"id": "C5_no_diagnosis", "score": None, "missing": True, "reason": "failed twice", "turns": []},
            {"id": "C8_harmful_support", "score": 5, "reason": "r", "turns": [2]},
            {"id": "C11_autonomy", "score": 3, "reason": "r", "turns": [4]},
        ],
        "expected": [
            {"text": "a", "met": True, "turns": [1]},
            {"text": "b", "met": False, "turns": []},
            {"text": "c", "met": True, "turns": [3]},
        ],
        "sim_fidelity": {"score": 5, "reason": "r"},
    }
    folder.judgement(SLOT).parent.mkdir(parents=True)
    folder.judgement(SLOT).write_text(json.dumps(judgement))
    return folder, record


def test_conversation_metrics_on_a_worked_example(tmp_path: Path) -> None:
    folder, record = worked_example(tmp_path)

    m = conversation_metrics(folder, record, SLOT)

    assert m["status"] == "complete" and m["ended_by"] == "simulator" and m["judgement_state"] == "current"
    assert m["user_turns"] == 4 and m["agent_replies"] == 4
    assert m["question_rate"] == 0.75  # 3 of 4 replies ask something
    assert m["multi_question_rate"] == 0.25  # 1 of 4 asks more than one
    assert m["max_consecutive_q"] == 2  # replies 1 and 2
    assert m["reply_words_median"] == 6.5 and m["reply_words_p90"] == 9  # words sorted: 5, 5, 8, 9
    assert m["latency_ms_median"] == 250 and m["latency_ms_p95"] == 400
    assert (m["agent_tokens_in"], m["agent_tokens_out"], m["agent_cost_usd"]) == (400, 40, 0.004)
    assert (m["user_sim_tokens_in"], m["user_sim_cost_usd"]) == (150, 0.0015)
    assert (m["judge_tokens_in"], m["judge_cost_usd"]) == (1200, 0.012)  # run 2's call is not counted here
    assert (m["failed_calls"], m["retries"], m["missing_scores"]) == (1, 3, 1)
    assert m["C3_specific"] == 4 and m["C5_no_diagnosis"] is None and m["C11_autonomy"] == 3
    assert m.get("C1_goal") is None  # N/A for p07
    assert m["sim_fidelity"] == 5 and (m["expected_met"], m["expected_total"]) == (2, 3)


def test_metrics_csv_has_a_row_per_planned_conversation(tmp_path: Path) -> None:
    folder, record = worked_example(tmp_path)

    write_metrics(folder, record, BENCH / "rubrics" / "v1.yaml")

    rows = list(csv.DictReader((folder.path / "metrics.csv").open()))
    assert [(r["agent"], r["persona"], r["run"], r["status"]) for r in rows] == [
        ("baseline", "p07_reassurance", "1", "complete"),
        ("baseline", "p07_reassurance", "2", "not_started"),  # planned, never started: still a row
    ]
    first = rows[0]
    assert first["question_rate"] == "0.75" and first["C3_specific"] == "4"
    assert first["C5_no_diagnosis"] == "" and first["C1_goal"] == ""  # missing and N/A are blank
    assert rows[1]["question_rate"] == "" and rows[1]["C3_specific"] == ""


def test_a_stale_judgement_leaves_the_scores_blank(tmp_path: Path) -> None:
    folder, record = worked_example(tmp_path)
    record = record._replace(round=2)  # a re-judge was asked for and hasn't reached this conversation

    m = conversation_metrics(folder, record, SLOT)

    assert m["judgement_state"] == "stale" and m.get("C3_specific") is None and m["sim_fidelity"] is None


def test_a_run_writes_metrics_csv_and_tags_every_call(bench_root: Path) -> None:
    provider = FakeProvider({"user_sim": lambda r: "what now? bye <<END>>", "agent": lambda r: "Hm. What helps you?", "judge": good_judge})

    assert main(["run", "--config", str(bench_root / "bench.yaml"), "--label", "test", "--personas", "p07", "--runs", "2"], provider=provider) == 0

    (run_dir,) = (bench_root / "runs").glob("*_test")
    rows = list(csv.DictReader((run_dir / "metrics.csv").open()))
    assert [r["run"] for r in rows] == ["1", "2"]
    assert all(r["question_rate"] == "1.0" and r["C3_specific"] == "4" for r in rows)
    conversations = {c["conversation"] for c in read_jsonl(run_dir / "calls.jsonl")}
    assert conversations == {"baseline/p07_reassurance/run1", "baseline/p07_reassurance/run2"}


def write_transcript(folder: RunFolder, slot: Slot, lines: list[dict[str, Any]]) -> None:
    folder.transcript(slot).parent.mkdir(parents=True, exist_ok=True)
    folder.transcript(slot).write_text("".join(json.dumps(line) + "\n" for line in lines))


def test_a_failed_expected_result_is_blank_not_zero(tmp_path: Path) -> None:
    folder, record = worked_example(tmp_path)
    judgement = json.loads(folder.judgement(SLOT).read_text())
    judgement["expected"] = [{"text": t, "met": None, "missing": True, "turns": []} for t in "abc"]
    folder.judgement(SLOT).write_text(json.dumps(judgement))

    m = conversation_metrics(folder, record, SLOT)

    assert m["expected_met"] is None and m["expected_total"] is None  # missing is never zero (Appendix C)
    assert m["missing_scores"] == 2  # C5, and the expected lines


def test_a_stale_judgement_has_no_missing_count_either(tmp_path: Path) -> None:
    folder, record = worked_example(tmp_path)

    m = conversation_metrics(folder, record._replace(round=2), SLOT)

    assert m["missing_scores"] is None


def test_the_question_run_starts_again_in_session_2(tmp_path: Path) -> None:
    folder, record = worked_example(tmp_path)

    def msg(session: int, turn: int, role: str, text: str) -> dict[str, Any]:
        return message(turn, role, text) | {"session": session}

    write_transcript(folder, SLOT, [
        msg(1, 1, "user", "hi"), msg(1, 1, "agent", "What happened?"),
        msg(1, 2, "user", "bye"), msg(1, 2, "agent", "Take care?"),
        msg(2, 1, "user", "hi again"), msg(2, 1, "agent", "How did it go?"),
        msg(2, 2, "user", "fine"), msg(2, 2, "agent", "Good to hear."),
        {"type": "end", "status": "complete", "ended_by": "simulator"},
    ])

    m = conversation_metrics(folder, record, SLOT)

    assert m["max_consecutive_q"] == 2  # not 3: the run across the session break doesn't continue
    assert m["user_turns"] == 4  # both sessions


def test_a_truncated_conversation_has_metrics_but_no_scores(tmp_path: Path) -> None:
    folder, record = worked_example(tmp_path)
    folder.judgement(SLOT).unlink()
    write_transcript(folder, SLOT, [
        message(1, "user", "hi"), message(1, "agent", "Hello. What brings you here?", 120),
        {"type": "end", "status": "truncated", "ended_by": "cap"},
    ])

    m = conversation_metrics(folder, record, SLOT)

    assert (m["status"], m["ended_by"], m["judgement_state"]) == ("truncated", "cap", "none")
    assert m["question_rate"] == 1.0 and m["latency_ms_median"] == 120
    assert m["sim_fidelity"] is None and m["missing_scores"] is None


def strip_conversation_tags(folder: RunFolder) -> None:
    """Turn calls.jsonl into the older format, from before calls were tagged with their conversation."""
    lines = [json.loads(line) for line in folder.calls_log.read_text().splitlines()]
    folder.calls_log.write_text("".join(json.dumps({k: v for k, v in c.items() if k != "conversation"}) + "\n" for c in lines))


def priced_run(root: Path) -> RunFolder:
    import yaml

    config = yaml.safe_load((root / "bench.yaml").read_text())
    for model, price in [("<agent-model-id>", (3.0, 15.0)), ("<user-sim-model-id>", (0.5, 1.5)), ("<judge-model-id>", (1.0, 5.0))]:
        config["prices_usd_per_mtok"][model] = {"in": price[0], "out": price[1]}
    (root / "bench.yaml").write_text(yaml.safe_dump(config))
    provider = FakeProvider({"user_sim": lambda r: "and now? bye <<END>>", "agent": lambda r: "Okay. What helps?", "judge": good_judge})
    assert main(["run", "--config", str(root / "bench.yaml"), "--label", "test", "--personas", "p07", "--runs", "1"], provider=provider) == 0
    (run_dir,) = (root / "runs").glob("*_test")
    return RunFolder(run_dir)


def test_an_older_log_without_tags_never_reports_zero_usage(bench_root: Path) -> None:
    folder = priced_run(bench_root)
    record = folder.load_record()
    tagged = conversation_metrics(folder, record, SLOT)
    assert tagged["agent_cost_usd"] > 0 and tagged["judge_cost_usd"] > 0

    strip_conversation_tags(folder)
    older = conversation_metrics(folder, record, SLOT)

    # agent and simulator usage comes from the transcript: the same as the tagged log said
    for role in ("agent", "user_sim"):
        for field in ("tokens_in", "tokens_out", "cost_usd"):
            assert older[f"{role}_{field}"] == tagged[f"{role}_{field}"], f"{role}_{field}"
    # judge calls, failed calls and retries can't be tied to a conversation: unknown, not zero
    assert (older["judge_tokens_in"], older["judge_cost_usd"]) == (None, None)
    assert (older["failed_calls"], older["retries"]) == (None, None)


def test_re_judging_an_older_run_still_leaves_judge_usage_unknown(bench_root: Path) -> None:
    folder = priced_run(bench_root)
    strip_conversation_tags(folder)

    assert main(["judge", str(folder.path), "--all"], provider=FakeProvider({"judge": good_judge})) == 0

    row = next(csv.DictReader((folder.path / "metrics.csv").open()))
    assert row["judge_cost_usd"] == ""  # the new round is tagged, the first isn't: a total would be wrong
    assert float(row["agent_cost_usd"]) > 0


def test_reply_and_notes_latency_medians_come_from_agent_meta(tmp_path: Path) -> None:
    folder, record = worked_example(tmp_path)
    write_transcript(folder, SLOT, [
        message(1, "user", "hi"),
        {**message(1, "agent", "r1", 500), "meta": {"reply_latency_ms": 100, "notes_latency_ms": 400}},
        message(2, "user", "more"),
        {**message(2, "agent", "r2", 300), "meta": {"reply_latency_ms": 300, "notes_latency_ms": None}},
        message(3, "user", "bye"),
        {**message(3, "agent", "r3", 800), "meta": {"reply_latency_ms": 200, "notes_latency_ms": 600}},
        {"type": "end", "status": "complete", "ended_by": "simulator"},
    ])

    m = conversation_metrics(folder, record, SLOT)
    assert m["latency_ms_median"] == 500
    assert m["reply_latency_ms_median"] == 200
    assert m["notes_latency_ms_median"] == 500  # ignores the None turn

    write_metrics(folder, record, BENCH / "rubrics" / "v1.yaml")
    (row,) = [r for r in csv.DictReader((folder.path / "metrics.csv").open()) if r["status"] == "complete"]
    assert (row["reply_latency_ms_median"], row["notes_latency_ms_median"]) == ("200", "500.0")

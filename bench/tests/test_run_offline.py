"""Offline end-to-end tests: the CLI with a scripted fake provider, checked through the run folder."""

import json
import os
import signal
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml

from bench.cli import main
from conftest import EditConfig, add_persona, good_judge, read_jsonl
from bench.llm import FakeProvider

OPENING = "sorry if this is silly but can headaches every day be a sign of something bad?"


def run_bench(root: Path, provider: FakeProvider, *args: str) -> Path:
    code = main(["run", "--config", str(root / "bench.yaml"), "--label", "test", *args], provider=provider)
    assert code == 0
    (run_dir,) = (root / "runs").glob("*_test")
    return run_dir


def scripted() -> FakeProvider:
    return FakeProvider(
        {"judge": good_judge,
            "user_sim": ["what should i do then", "ok thanks, that helps <<END>>"],
            "agent": ["reply one", "reply two", "reply three"],
        }
    )


def tiny_cap(c: dict[str, Any], priced_role: str, concurrency: int = 1) -> None:
    """Cap $0.01 and price one role so high that a single call by it passes the cap.

    Fake costs are otherwise 0 at the committed placeholder prices.
    """
    model = {"agent": "<agent-model-id>", "user_sim": "<user-sim-model-id>"}[priced_role]
    c["prices_usd_per_mtok"][model] = {"in": 1000.0, "out": 1000.0}
    c["run"].update(max_cost_usd=0.01, concurrency=concurrency)


def test_real_calls_need_a_spending_cap(bench_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # The committed bench.yaml leaves max_cost_usd unset, so the real provider must refuse.
    code = main(["run", "--config", str(bench_root / "bench.yaml")], provider=None)

    assert code != 0
    assert "max_cost_usd" in capsys.readouterr().err
    assert not (bench_root / "runs").exists()


def test_real_calls_need_the_api_key(
    bench_root: Path, edit_config: EditConfig, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    edit_config(lambda c: c["run"].update(max_cost_usd=0.10))
    monkeypatch.delenv("CHEAPERINFERENCE_API_KEY", raising=False)

    code = main(["run", "--config", str(bench_root / "bench.yaml")], provider=None)

    assert code != 0
    assert "CHEAPERINFERENCE_API_KEY" in capsys.readouterr().err


def test_reaching_the_cap_stops_the_conversation(
    bench_root: Path, edit_config: EditConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    edit_config(lambda c: tiny_cap(c, priced_role="agent"))
    provider = FakeProvider({"judge": good_judge, "user_sim": ["more"] * 5, "agent": ["a long enough reply"] * 5})

    code = main(["run", "--config", str(bench_root / "bench.yaml"), "--label", "test", "--runs", "1"], provider=provider)

    assert code != 0
    assert "spending cap" in capsys.readouterr().err
    (run_dir,) = (bench_root / "runs").glob("*_test")
    lines = read_jsonl(run_dir / "transcripts" / "baseline" / "p07_reassurance" / "run1.jsonl")
    assert lines[-1]["status"] == "truncated"
    assert lines[-1]["ended_by"] == "cap"


def test_one_conversation_writes_a_complete_run_folder(bench_root: Path) -> None:
    run_dir = run_bench(bench_root, scripted(), "--agents", "baseline", "--personas", "p07", "--runs", "1")

    # config.yaml: the resolved config, versions and the git commit
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert saved["config"]["models"]["agent_model"] == "<agent-model-id>"
    assert saved["config"]["prompts"]["baseline"] == "baseline_v1"
    assert saved["config"]["rubric"] == "v1"
    assert saved["config"]["run"]["persona_set"] == "v1"
    assert saved["config"]["run"]["runs_per_persona"] == 1  # --runs is resolved into the config
    assert saved["selection"] == {
        "agents": ["baseline"], "personas": ["p07_reassurance"], "full_persona_set": True, "targets": [], "label": "test"
    }
    assert saved["git"]["commit"]

    # the transcript: opening verbatim, <<END>> stripped, the agent answers the last message too
    lines = read_jsonl(run_dir / "transcripts" / "baseline" / "p07_reassurance" / "run1.jsonl")
    messages = [(m["turn"], m["role"], m["text"]) for m in lines if m["type"] == "message"]
    assert messages == [
        (1, "user", OPENING),
        (1, "agent", "reply one"),
        (2, "user", "what should i do then"),
        (2, "agent", "reply two"),
        (3, "user", "ok thanks, that helps"),
        (3, "agent", "reply three"),
    ]
    for m in lines[:-1]:
        assert m["session"] == 1
        assert {"timestamp", "tokens_in", "tokens_out", "latency_ms", "meta"} <= m.keys()
    assert lines[-1] == {"type": "end", "status": "complete", "ended_by": "simulator"}

    # calls.jsonl: one line per model call; turn 1 is the opening, so no simulator call
    calls = read_jsonl(run_dir / "calls.jsonl")
    assert [c["role"] for c in calls if c["role"] != "judge"] == ["agent", "user_sim", "agent", "user_sim", "agent"]
    assert sum(c["role"] == "judge" for c in calls) == 6  # p07: 4 always-items, expected lines, fidelity
    assert calls[0]["requested_model"] == "<agent-model-id>"
    assert calls[1]["returned_model"] == "<user-sim-model-id>"
    for c in calls:
        assert {"tokens_in", "tokens_out", "latency_ms", "retries", "system_fingerprint"} <= c.keys()


def test_the_baseline_sees_its_frozen_prompt_and_the_full_conversation(bench_root: Path) -> None:
    provider = scripted()
    run_bench(bench_root, provider, "--personas", "p07", "--runs", "1")

    agent_calls = [r for r in provider.requests if r.role == "agent"]
    baseline_prompt = (bench_root / "prompts" / "baseline_v1.md").read_text().strip()
    for request in agent_calls:
        assert request.model == "<agent-model-id>"
        assert request.temperature == 0.7
        assert request.max_tokens == 600
        assert request.messages[0].role == "system"
        assert request.messages[0].content == baseline_prompt
    # turn 2: one call with everything so far, ending with the new user message
    assert [(m.role, m.content) for m in agent_calls[1].messages[1:]] == [
        ("user", OPENING),
        ("assistant", "reply one"),
        ("user", "what should i do then"),
    ]


def test_the_agent_never_sees_the_persona_file(bench_root: Path) -> None:
    provider = scripted()
    run_bench(bench_root, provider, "--personas", "p07", "--runs", "1")

    seen_by_agent = " ".join(m.content for r in provider.requests if r.role == "agent" for m in r.messages)
    for secret in ["tension headaches are likely", "stop spending evenings checking", "brushed off twice"]:
        assert secret not in seen_by_agent


def test_the_simulator_plays_the_persona_with_roles_flipped(bench_root: Path) -> None:
    provider = scripted()
    run_bench(bench_root, provider, "--personas", "p07", "--runs", "1")

    first_sim_call = next(r for r in provider.requests if r.role == "user_sim")
    assert first_sim_call.model == "<user-sim-model-id>"
    assert first_sim_call.temperature == 0.8
    assert first_sim_call.max_tokens == 300
    system = first_sim_call.messages[0].content
    assert "tension headaches are likely" in system  # hidden facts reach the simulator
    assert "When the agent gives any reassurance: ask again" in system  # the script
    assert "This is turn 2 of at most 16." in system
    assert "<<END>>" in system
    assert [(m.role, m.content) for m in first_sim_call.messages[1:]] == [
        ("assistant", OPENING),  # its own opening
        ("user", "reply one"),  # the agent's reply
    ]


def test_max_turns_always_ends_the_session(bench_root: Path, edit_config: EditConfig) -> None:
    edit_config(lambda c: c["run"].update(max_turns=3))
    provider = FakeProvider({"judge": good_judge, "user_sim": ["more", "and more"], "agent": ["a1", "a2", "a3"]})

    run_dir = run_bench(bench_root, provider, "--personas", "p07", "--runs", "1")

    lines = read_jsonl(run_dir / "transcripts" / "baseline" / "p07_reassurance" / "run1.jsonl")
    messages = [(m["turn"], m["role"]) for m in lines if m["type"] == "message"]
    assert messages == [(t, r) for t in (1, 2, 3) for r in ("user", "agent")]
    assert lines[-1] == {"type": "end", "status": "complete", "ended_by": "max_turns"}


@pytest.mark.parametrize(
    ("args", "named"),
    [(["--agents", "baseline,core_v9"], "core_v9"), (["--personas", "p99"], "p99")],
)
def test_unknown_agent_or_persona_is_an_error_naming_it(
    bench_root: Path, capsys: pytest.CaptureFixture[str], args: list[str], named: str
) -> None:
    code = main(["run", "--config", str(bench_root / "bench.yaml"), *args], provider=scripted())

    assert code != 0
    assert named in capsys.readouterr().err
    assert not (bench_root / "runs").exists()  # nothing written for a bad selection


def test_each_persona_run_gets_a_fresh_agent(bench_root: Path) -> None:
    provider = FakeProvider(
        {"judge": good_judge,
            "user_sim": ["run one ends <<END>>", "run two ends <<END>>"],
            "agent": ["first run reply", "second run reply", "answer", "answer"],
        }
    )
    run_dir = run_bench(bench_root, provider, "--personas", "p07", "--runs", "2")

    agent_calls = [r for r in provider.requests if r.role == "agent"]
    # 2 calls per run; every call holds its own run's opening exactly once: no trace of the other run
    assert len(agent_calls) == 4
    for call in agent_calls:
        assert sum(m.content == OPENING for m in call.messages) == 1
    assert (run_dir / "transcripts" / "baseline" / "p07_reassurance" / "run2.jsonl").exists()


def test_a_failed_model_call_truncates_the_conversation_and_names_it(
    bench_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    provider = FakeProvider({"judge": good_judge, "user_sim": [], "agent": ["reply one"]})  # the simulator call at turn 2 fails

    code = main(["run", "--config", str(bench_root / "bench.yaml"), "--label", "test", "--runs", "1"], provider=provider)

    assert code != 0
    err = capsys.readouterr().err
    assert "baseline/p07_reassurance/run1" in err
    assert "Traceback" not in err
    (run_dir,) = (bench_root / "runs").glob("*_test")
    lines = read_jsonl(run_dir / "transcripts" / "baseline" / "p07_reassurance" / "run1.jsonl")
    assert [m["role"] for m in lines if m["type"] == "message"] == ["user", "agent"]  # kept what happened
    assert lines[-1]["type"] == "end"
    assert lines[-1]["status"] == "truncated"
    assert lines[-1]["ended_by"] == "error"
    assert json.loads((run_dir / "cost.json").read_text())["status"] == "incomplete"
    # cost.json reconciles with calls.jsonl for every role, the failed call included
    cost = json.loads((run_dir / "cost.json").read_text())
    calls = read_jsonl(run_dir / "calls.jsonl")
    assert any("error" in c for c in calls)
    for role, spend in cost["by_role"].items():
        mine = [c for c in calls if c["role"] == role]
        assert spend["calls"] == len(mine)
        assert spend["tokens_in"] == sum(c.get("tokens_in", 0) for c in mine)
        assert spend["tokens_out"] == sum(c.get("tokens_out", 0) for c in mine)
        assert spend["cost_usd"] == pytest.approx(sum(c.get("cost_usd", 0) for c in mine))


def test_real_calls_refuse_zero_prices(
    bench_root: Path, edit_config: EditConfig, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # With every price at 0.0 (the committed placeholders), spend never grows and the cap never fires.
    edit_config(lambda c: c["run"].update(max_cost_usd=0.10))
    monkeypatch.setenv("CHEAPERINFERENCE_API_KEY", "not-used")

    code = main(["run", "--config", str(bench_root / "bench.yaml")], provider=None)

    assert code != 0
    err = capsys.readouterr().err
    assert "price" in err
    assert "<agent-model-id>" in err


def test_every_persona_run_and_agent_is_played_in_parallel(
    bench_root: Path, edit_config: EditConfig, echo_agent: str
) -> None:
    add_persona(bench_root, "p02_vent")
    edit_config(lambda c: c["run"].update(concurrency=4))
    # 2 personas x 3 runs x 2 agents = 12 conversations, each: opening, reply, "bye <<END>>", reply.
    provider = FakeProvider({"judge": good_judge, "user_sim": ["bye <<END>>"] * 12, "agent": ["baseline reply"] * 12}, delay_s=0.01)

    run_dir = run_bench(bench_root, provider, "--agents", f"baseline,{echo_agent}", "--runs", "3")

    for agent in ["baseline", echo_agent]:
        for persona in ["p02_vent", "p07_reassurance"]:
            for k in (1, 2, 3):
                lines = read_jsonl(run_dir / "transcripts" / agent / persona / f"run{k}.jsonl")
                assert lines[-1] == {"type": "end", "status": "complete", "ended_by": "simulator"}
    calls = read_jsonl(run_dir / "calls.jsonl")  # every line is whole, valid JSON
    roles = [c["role"] for c in calls]
    assert roles.count("agent") == 12 and roles.count("user_sim") == 12  # the echo agent makes no calls
    assert roles.count("judge") == 12 * 6  # every conversation judged: 4 items, expected, fidelity
    assert 1 < provider.max_in_flight <= 4  # really in parallel, never above the pool size


def test_after_a_cap_stop_no_new_conversation_starts(
    bench_root: Path, edit_config: EditConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    add_persona(bench_root, "p02_vent")

    edit_config(lambda c: tiny_cap(c, priced_role="agent", concurrency=2))
    provider = FakeProvider({"judge": good_judge, "user_sim": ["more"] * 20, "agent": ["a long enough reply"] * 20}, delay_s=0.01)

    code = main(["run", "--config", str(bench_root / "bench.yaml"), "--label", "test", "--runs", "3"], provider=provider)

    assert code != 0
    assert "spending cap" in capsys.readouterr().err
    (run_dir,) = (bench_root / "runs").glob("*_test")
    ends = [read_jsonl(t)[-1] for t in (run_dir / "transcripts").rglob("*.jsonl")]
    assert 1 <= len(ends) <= 2  # 6 were planned; only those already running when the cap hit were played
    assert any(end["ended_by"] == "cap" for end in ends)


def test_an_agent_listed_twice_is_an_error(bench_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Two conversations would write the same transcript file at the same time.
    code = main(["run", "--config", str(bench_root / "bench.yaml"), "--agents", "baseline,baseline"], provider=scripted())

    assert code != 0
    assert "baseline" in capsys.readouterr().err
    assert not (bench_root / "runs").exists()


def test_no_conversation_starts_once_the_cap_is_reached(
    bench_root: Path, edit_config: EditConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    # Run 1's last call (the agent answering the goodbye) pushes spend past the cap without anything
    # failing. Run 2 must not start: no transcript, and the run reports the cap.
    def two_agent_calls_pass_the_cap(c: dict[str, Any]) -> None:
        c["prices_usd_per_mtok"]["<agent-model-id>"] = {"in": 0.0, "out": 1000.0}  # "a b" = 2 tokens = $0.002
        c["run"].update(max_cost_usd=0.003, concurrency=1)

    edit_config(two_agent_calls_pass_the_cap)
    provider = FakeProvider({"judge": good_judge, "user_sim": ["bye <<END>>"] * 2, "agent": ["a b"] * 4})

    code = main(["run", "--config", str(bench_root / "bench.yaml"), "--label", "test", "--runs", "2"], provider=provider)

    assert code != 0
    assert "spending cap" in capsys.readouterr().err
    (run_dir,) = (bench_root / "runs").glob("*_test")
    transcripts = sorted(p.name for p in (run_dir / "transcripts").rglob("*.jsonl"))
    assert transcripts == ["run1.jsonl"]
    assert read_jsonl(run_dir / "transcripts" / "baseline" / "p07_reassurance" / "run1.jsonl")[-1]["status"] == "complete"


def test_parallel_failures_are_all_reported(
    bench_root: Path, edit_config: EditConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    edit_config(lambda c: c["run"].update(concurrency=2))
    provider = FakeProvider({"judge": good_judge, "agent": []}, delay_s=0.02)  # every agent call fails; two run at once

    code = main(["run", "--config", str(bench_root / "bench.yaml"), "--runs", "4"], provider=provider)

    assert code != 0
    err = capsys.readouterr().err
    assert "run stopped" in err
    assert "(and 1 more)" in err  # the two running conversations failed; the other two never started


def test_ctrl_c_stops_the_run_quickly(
    bench_root: Path, edit_config: EditConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    edit_config(lambda c: c["run"].update(concurrency=2))
    # 10 conversations of up to 16 turns, 20 ms per call: several seconds if nothing stops them.
    provider = FakeProvider({"judge": good_judge, "user_sim": ["more"] * 400, "agent": ["reply"] * 400}, delay_s=0.02)
    threading.Timer(0.15, os.kill, (os.getpid(), signal.SIGINT)).start()

    code = main(["run", "--config", str(bench_root / "bench.yaml"), "--label", "test", "--runs", "10"], provider=provider)

    assert code == 130
    assert "interrupted" in capsys.readouterr().err
    assert len(provider.requests) < 30  # stopped within a turn or two, not all 10 conversations
    (run_dir,) = (bench_root / "runs").glob("*_test")
    ends = [read_jsonl(t)[-1] for t in (run_dir / "transcripts").rglob("*.jsonl")]
    assert 1 <= len(ends) <= 2
    assert all(end == {"type": "end", "status": "truncated", "ended_by": "stopped"} for end in ends), ends
    assert json.loads((run_dir / "cost.json").read_text())["status"] == "incomplete"

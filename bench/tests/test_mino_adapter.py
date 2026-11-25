"""The Mino adapter: Mino (the `main-mino` repository) run as a bench agent (bench spec §7, §19 v24).

Mino is optional. Every test that runs it asks for the `mino_package` fixture, which skips without Mino
installed. The missing-install test runs either way.
"""

import importlib.util
import json
import re
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx2
import openai
import pytest
import yaml

from bench.agents.baseline import BaselineAgent
from bench.cli import main
from bench.config import load_config
from bench.llm import FakeProvider, LLMClient, ProviderRequest, read_logged_calls
from conftest import CONFIG_TEMPLATE, EditConfig, good_judge, only_returning_persona, read_jsonl

BENCH = Path(__file__).parents[1]
MINO_CONVERSATION = "mino/p12_returning/run1"


@pytest.fixture
def mino_package() -> ModuleType:
    package: ModuleType = pytest.importorskip("mino")
    return package


def is_notes_call(request: ProviderRequest) -> bool:
    from bench.agents.mino import notes_guidance

    return request.messages[0].content == notes_guidance().strip()


def scripted_agent(request: ProviderRequest) -> str:
    """Replies that depend only on the request, so the baseline and Mino get the same ones."""
    if is_notes_call(request):
        return f"- note from turn {len(request.messages[1].content)}"
    return f"reply to: {request.messages[-1].content}"


def run(root: Path, *args: str, provider: FakeProvider) -> int:
    return main(["run", "--config", str(root / "bench.yaml"), "--label", "test", "--runs", "1", *args], provider=provider)


def the_run(root: Path) -> Path:
    (run_dir,) = (root / "runs").glob("*_test")
    return run_dir


# --- without Mino --------------------------------------------------------------------------------------


def test_mino_without_its_package_names_the_install_command(
    bench_root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "mino" else find_spec(name, *a))

    code = main(["run", "--config", str(bench_root / "bench.yaml"), "--agents", "baseline,mino", "--dry-run"])

    assert code != 0
    assert "pip install -e <path to main-mino>" in capsys.readouterr().err
    assert not (bench_root / "runs").exists()


# --- with Mino -----------------------------------------------------------------------------------------


def test_minos_reply_requests_are_the_baselines(tmp_path: Path, mino_package: ModuleType) -> None:
    """A Step-2 skeleton invariant: Mino sends the baseline's request (same guidance, same framing).
    Update or remove this test when Mino's reply context stops being `baseline_v1` (Mino roadmap Step 3/4)."""
    from bench.agents.mino import MinoAgent

    config = load_config(CONFIG_TEMPLATE)
    requests = {}
    for name, factory in (("baseline", BaselineAgent), ("mino", MinoAgent)):
        provider = FakeProvider({"agent": scripted_agent})
        agent = factory(LLMClient(config, provider, tmp_path / f"{name}.jsonl"), config, BENCH / "prompts")
        agent.start_session("p12/run1", 1)
        agent.respond("my manager keeps piling work on me")
        agent.respond("it's every {week}, honestly")  # braces must survive both framings
        agent.start_session("p12/run1", 2)
        agent.respond("i talked to my manager")
        requests[name] = [r for r in provider.requests if not is_notes_call(r)]

    assert len(requests["mino"]) == 3
    assert [r.messages for r in requests["mino"]] == [r.messages for r in requests["baseline"]]


def test_a_mino_run_plays_both_sessions_with_two_calls_a_turn(bench_root: Path, mino_package: ModuleType) -> None:
    only_returning_persona(bench_root)
    provider = FakeProvider({"judge": good_judge, "user_sim": ["ok bye <<END>>"] * 4, "agent": scripted_agent})

    assert run(bench_root, "--agents", "baseline,mino", provider=provider) == 0

    run_dir = the_run(bench_root)
    lines = read_jsonl(run_dir / "transcripts" / "mino" / "p12_returning" / "run1.jsonl")
    assert lines[-1] == {"type": "end", "status": "complete", "ended_by": "simulator"}
    replies = [m for m in lines if m["type"] == "message" and m["role"] == "agent"]
    assert len(replies) == 4  # 2 sessions x 2 turns
    for reply in replies:  # the transcript keeps tokens and latency; the call count is in calls.jsonl
        assert set(reply["meta"]) == {"reply_latency_ms", "notes_latency_ms"}
        assert reply["meta"]["notes_latency_ms"] is not None
    logged = read_logged_calls(run_dir / "calls.jsonl")
    assert len([c for c in logged if c.conversation == MINO_CONVERSATION and c.role == "agent"]) == 8

    # session 2's notes call sees session 1's notes
    notes_calls = [r for r in provider.requests if r.role == "agent" and is_notes_call(r)]
    assert len(notes_calls) == 4
    assert "note from turn" in notes_calls[2].messages[1].content.split("Latest exchange:")[0]
    # the judge saw the agent's replies, never the meta
    assert not any("notes_latency_ms" in m.content for r in provider.requests if r.role == "judge" for m in r.messages)


def test_a_mino_run_records_minos_commit(bench_root: Path, mino_package: ModuleType) -> None:
    only_returning_persona(bench_root)
    provider = FakeProvider({"judge": good_judge, "user_sim": ["ok bye <<END>>"] * 2, "agent": scripted_agent})

    assert run(bench_root, "--agents", "mino", provider=provider) == 0

    run_dir = the_run(bench_root)
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert set(saved["git"]) == set(saved["mino_git"]) == {"commit", "dirty"}
    source = Path(str(mino_package.__file__)).parent
    head = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.returncode == 0:  # an editable install from Mino's repository
        assert saved["mino_git"]["commit"] == head.stdout.strip()
    assert re.search(r"^\| Mino commit \| ", (run_dir / "report.md").read_text(), re.M)


def test_a_run_without_mino_records_no_mino_commit(bench_root: Path) -> None:
    only_returning_persona(bench_root)
    provider = FakeProvider({"judge": good_judge, "user_sim": ["ok bye <<END>>"] * 2, "agent": ["reply"] * 4})

    assert run(bench_root, provider=provider) == 0

    run_dir = the_run(bench_root)
    assert "mino_git" not in yaml.safe_load((run_dir / "config.yaml").read_text())
    assert "Mino commit" not in (run_dir / "report.md").read_text()


def test_usage_covers_both_calls_and_matches_minos_own_totals(tmp_path: Path, mino_package: ModuleType) -> None:
    from bench.agents.mino import MinoAgent

    config = load_config(CONFIG_TEMPLATE)
    agent = MinoAgent(LLMClient(config, FakeProvider({"agent": scripted_agent}), tmp_path / "calls.jsonl"), config, BENCH)
    agent.start_session("p01/run1", 1)
    turns = [agent.respond(text) for text in ("hello there", "my heart races before meetings", "thanks")]

    assert [t.usage.calls for t in turns] == [2, 2, 2]
    session = agent._session
    assert session is not None
    assert sum(t.usage.tokens_in for t in turns) == session.tokens_in
    assert sum(t.usage.tokens_out for t in turns) == session.tokens_out
    logged = read_logged_calls(tmp_path / "calls.jsonl")
    assert sum(c.tokens_in for c in logged) == session.tokens_in  # the bench's own log agrees


def test_a_failed_notes_call_still_completes_the_turn(tmp_path: Path, mino_package: ModuleType) -> None:
    from bench.agents.mino import MinoAgent

    def notes_fail(request: ProviderRequest) -> str:
        if is_notes_call(request):
            raise openai.APIConnectionError(request=httpx2.Request("POST", "https://example.invalid/v1"))
        return "a reply"

    config = load_config(CONFIG_TEMPLATE)
    agent = MinoAgent(LLMClient(config, FakeProvider({"agent": notes_fail}), tmp_path / "calls.jsonl"), config, BENCH)
    agent.start_session("p01/run1", 1)
    turn = agent.respond("hello")

    assert turn.reply == "a reply"
    assert turn.usage.calls == 2  # the failed call counts too
    assert turn.meta["notes_latency_ms"] is None
    assert isinstance(turn.meta["reply_latency_ms"], int)
    errors = [c.error for c in read_logged_calls(tmp_path / "calls.jsonl") if c.error]
    assert len(errors) == 1


def test_the_cap_during_a_notes_call_stops_the_run(bench_root: Path, edit_config: EditConfig, mino_package: ModuleType) -> None:
    only_returning_persona(bench_root)

    def costly_agent(c: dict[str, Any]) -> None:
        c["prices_usd_per_mtok"]["<agent-model-id>"] = {"in": 1000.0, "out": 1000.0}
        c["run"].update(max_cost_usd=0.001, concurrency=1)

    edit_config(costly_agent)
    provider = FakeProvider({"judge": good_judge, "user_sim": ["ok bye <<END>>"] * 2, "agent": scripted_agent})

    assert run(bench_root, "--agents", "mino", provider=provider) != 0

    # the first reply spent past the cap, so the notes call after it was refused, not logged as a failed note
    assert [is_notes_call(r) for r in provider.requests if r.role == "agent"] == [False]
    lines = read_jsonl(the_run(bench_root) / "transcripts" / "mino" / "p12_returning" / "run1.jsonl")
    assert lines[-1] == {"type": "end", "status": "truncated", "ended_by": "cap"}
    cost = json.loads((the_run(bench_root) / "cost.json").read_text())
    assert cost["status"] == "incomplete"


def dry_run(root: Path, capsys: pytest.CaptureFixture[str], *args: str) -> str:
    assert main(["run", "--config", str(root / "bench.yaml"), "--dry-run", "--runs", "1", *args]) == 0
    return capsys.readouterr().out


def agent_row(out: str) -> tuple[int, float]:
    match = re.search(r"^agent\s+(\d+)\s+\d+\s+\d+\s+([0-9.]+)", out, re.M)
    assert match, out
    return int(match.group(1)), float(match.group(2))


def test_the_dry_run_counts_minos_notes_calls(
    bench_root: Path, capsys: pytest.CaptureFixture[str], mino_package: ModuleType
) -> None:
    baseline_calls, _ = agent_row(dry_run(bench_root, capsys, "--personas", "p07", "--agents", "baseline"))
    out = dry_run(bench_root, capsys, "--personas", "p07", "--agents", "baseline,mino")

    # p07: one session of 16 turns. The baseline makes 16 calls, Mino 16 replies and 16 notes.
    assert baseline_calls == 16
    assert agent_row(out)[0] == 16 + 32
    assert "mino also makes a notes call" in out


def test_the_dry_run_bounds_a_full_length_mino_run(
    bench_root: Path, edit_config: EditConfig, capsys: pytest.CaptureFixture[str], mino_package: ModuleType
) -> None:
    def priced_short(c: dict[str, Any]) -> None:
        c["prices_usd_per_mtok"]["<agent-model-id>"] = {"in": 3.0, "out": 15.0}
        c["prices_usd_per_mtok"]["<user-sim-model-id>"] = {"in": 0.5, "out": 1.5}
        c["prices_usd_per_mtok"]["<judge-model-id>"] = {"in": 1.0, "out": 5.0}
        c["run"]["max_turns"] = 4
        c["max_tokens"].update(agent=20, user_sim=10, judge=60)

    edit_config(priced_short)
    only_returning_persona(bench_root)  # two sessions: notes carry over into session 2
    _, estimated = agent_row(dry_run(bench_root, capsys, "--agents", "mino"))

    # the worst real run: every session to max_turns, every reply and every note exactly max_tokens (fake tokens are words)
    provider = FakeProvider({"judge": good_judge, "user_sim": [" ".join(["more"] * 10)] * 6, "agent": [" ".join(["word"] * 20)] * 16})
    assert run(bench_root, "--agents", "mino", provider=provider) == 0
    cost = json.loads((the_run(bench_root) / "cost.json").read_text())

    assert cost["by_role"]["agent"]["calls"] == 16  # 2 sessions x 4 turns x 2 calls
    assert cost["by_role"]["agent"]["cost_usd"] <= estimated + 1e-4

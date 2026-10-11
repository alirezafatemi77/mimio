"""Cost management through the CLI: spend by role, cost.json, run status (bench spec §13, §14)."""

import json
from pathlib import Path
from typing import Any

import pytest

from bench.cli import main
from bench.llm import FakeProvider, ProviderRequest
from conftest import EditConfig, add_persona, good_judge, read_jsonl


def quick_or_long(request: ProviderRequest) -> str:
    """The simulator for the persona marked QUICK says bye at once; the other never ends."""
    return "bye <<END>>" if "QUICK" in request.messages[0].content else "tell me more"


def test_a_cap_stop_marks_the_run_incomplete_and_keeps_finished_conversations(
    bench_root: Path, edit_config: EditConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    add_persona(bench_root, "p02_quick", goal="QUICK: just wants one answer")

    def priced_agent(c: dict[str, Any]) -> None:
        c["prices_usd_per_mtok"]["<agent-model-id>"] = {"in": 100.0, "out": 100.0}
        c["run"].update(max_cost_usd=0.05, concurrency=2)

    edit_config(priced_agent)
    provider = FakeProvider({"judge": good_judge, "user_sim": quick_or_long, "agent": ["a reply"] * 100}, delay_s=0.005)

    code = main(["run", "--config", str(bench_root / "bench.yaml"), "--label", "test", "--runs", "1"], provider=provider)

    assert code != 0
    assert "spending cap" in capsys.readouterr().err
    (run_dir,) = (bench_root / "runs").glob("*_test")
    quick = read_jsonl(run_dir / "transcripts" / "baseline" / "p02_quick" / "run1.jsonl")
    long = read_jsonl(run_dir / "transcripts" / "baseline" / "p07_reassurance" / "run1.jsonl")
    assert quick[-1] == {"type": "end", "status": "complete", "ended_by": "simulator"}  # finished: kept
    # truncated: by the cap itself, or stopped because the quick conversation's judging hit the cap first
    assert long[-1]["status"] == "truncated"
    assert long[-1]["ended_by"] in ("cap", "stopped")
    cost = json.loads((run_dir / "cost.json").read_text())
    assert cost["status"] == "incomplete"
    assert cost["cap_usd"] == 0.05
    # spend reached the cap, and passed it by at most the 2 calls that can be in flight (§13)
    largest_call = max(c["cost_usd"] for c in read_jsonl(run_dir / "calls.jsonl"))
    assert 0.05 <= cost["spent_usd"] <= 0.05 + 2 * largest_call


def test_cost_json_totals_by_role_match_the_call_log(bench_root: Path, edit_config: EditConfig) -> None:
    def priced(c: dict[str, Any]) -> None:
        c["prices_usd_per_mtok"]["<agent-model-id>"] = {"in": 3.0, "out": 15.0}
        c["prices_usd_per_mtok"]["<user-sim-model-id>"] = {"in": 0.5, "out": 1.5}
        c["run"].update(concurrency=3)

    edit_config(priced)
    add_persona(bench_root, "p02_vent")
    provider = FakeProvider({"judge": good_judge, "user_sim": ["more", "bye <<END>>"] * 6, "agent": ["reply one two"] * 18}, delay_s=0.002)

    code = main(["run", "--config", str(bench_root / "bench.yaml"), "--label", "test", "--runs", "3"], provider=provider)

    assert code == 0
    (run_dir,) = (bench_root / "runs").glob("*_test")
    cost = json.loads((run_dir / "cost.json").read_text())
    calls = read_jsonl(run_dir / "calls.jsonl")
    for role in ("agent", "user_sim", "judge"):
        mine = [c for c in calls if c["role"] == role]
        assert cost["by_role"][role] == {
            "calls": len(mine),
            "tokens_in": sum(c["tokens_in"] for c in mine),
            "tokens_out": sum(c["tokens_out"] for c in mine),
            "cost_usd": pytest.approx(sum(c["cost_usd"] for c in mine)),
        }
        assert cost["by_role"][role]["calls"] > 0
    assert cost["by_role"]["agent"]["cost_usd"] > 0 and cost["by_role"]["user_sim"]["cost_usd"] > 0
    assert cost["spent_usd"] == pytest.approx(sum(r["cost_usd"] for r in cost["by_role"].values()))
    assert cost["cap_usd"] is None
    # §13: every planned conversation finished and was judged
    assert cost["status"] == "complete"


def test_cost_json_never_stays_running(bench_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # A failure after the run folder exists but before any conversation (here: a missing prompt).
    (bench_root / "prompts" / "simulator_v1.md").unlink()

    code = main(["run", "--config", str(bench_root / "bench.yaml"), "--label", "test"], provider=FakeProvider({"judge": good_judge, }))

    assert code != 0
    (run_dir,) = (bench_root / "runs").glob("*_test")
    assert json.loads((run_dir / "cost.json").read_text())["status"] == "incomplete"

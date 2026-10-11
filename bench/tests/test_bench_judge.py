"""`bench judge <run_dir>`: finish judging after a stop, or re-judge with --all; run status (bench spec §13, §15)."""

import json
from pathlib import Path
from typing import Any

import pytest

from bench.cli import main
from bench.llm import FakeProvider, ProviderRequest
from conftest import EditConfig, good_judge, read_jsonl


def run(root: Path, provider: FakeProvider, *args: str) -> tuple[int, Path]:
    code = main(["run", "--config", str(root / "bench.yaml"), "--label", "test", *args], provider=provider)
    (run_dir,) = (root / "runs").glob("*_test")
    return code, run_dir


def judgement(run_dir: Path, run_no: int = 1) -> Path:
    return run_dir / "judgements" / "baseline" / "p07_reassurance" / f"run{run_no}.json"


def cost(run_dir: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((run_dir / "cost.json").read_text())
    return data


def priced_judge_tiny_cap(c: dict[str, Any]) -> None:
    c["prices_usd_per_mtok"]["<judge-model-id>"] = {"in": 0.0, "out": 1000.0}
    c["run"].update(max_cost_usd=0.01)  # a couple of wordy judge calls pass it


def wordy_judge(request: ProviderRequest) -> str:
    return good_judge(request) + " " + " ".join(["note"] * 6)


def test_a_cap_stop_in_judging_can_be_finished_with_more_budget(
    bench_root: Path, edit_config: EditConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    edit_config(priced_judge_tiny_cap)
    code, run_dir = run(bench_root, FakeProvider({"user_sim": lambda r: "bye <<END>>", "agent": lambda r: "a reply", "judge": wordy_judge}), "--personas", "p07", "--runs", "1")
    assert code != 0
    assert not judgement(run_dir).exists()
    before = cost(run_dir)
    assert before["status"] == "incomplete"

    provider = FakeProvider({"judge": good_judge})
    code = main(["judge", str(run_dir), "--max-cost-usd", "1.0"], provider=provider)

    assert code == 0
    assert judgement(run_dir).exists()
    after = cost(run_dir)
    assert after["status"] == "complete"
    assert after["cap_usd"] == 1.0
    # spend carries on from the run: the same totals, plus the new judge calls
    assert after["by_role"]["judge"]["calls"] == before["by_role"]["judge"]["calls"] + len(provider.requests)
    assert after["spent_usd"] >= before["spent_usd"]
    assert {r.role for r in provider.requests} == {"judge"}  # no new conversation
    assert "complete" in capsys.readouterr().out


def test_without_more_budget_judging_still_stops_at_the_cap(
    bench_root: Path, edit_config: EditConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    edit_config(priced_judge_tiny_cap)
    _, run_dir = run(bench_root, FakeProvider({"user_sim": lambda r: "bye <<END>>", "agent": lambda r: "a reply", "judge": wordy_judge}), "--personas", "p07", "--runs", "1")

    code = main(["judge", str(run_dir)], provider=FakeProvider({"judge": good_judge}))  # the run's own cap

    assert code != 0
    assert "spending cap" in capsys.readouterr().err
    assert cost(run_dir)["status"] == "incomplete"


def test_a_truncated_conversation_keeps_the_run_incomplete(bench_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, run_dir = run(bench_root, FakeProvider({"user_sim": lambda r: "more", "agent": [], "judge": good_judge}), "--runs", "1")
    assert code != 0  # the agent failed: truncated, never judged

    provider = FakeProvider({"judge": good_judge})
    code = main(["judge", str(run_dir)], provider=provider)

    assert code == 0
    assert provider.requests == []  # a truncated conversation can't be judged
    assert cost(run_dir)["status"] == "incomplete"
    assert "truncated" in capsys.readouterr().out


def test_a_conversation_that_never_started_keeps_the_run_incomplete(bench_root: Path, edit_config: EditConfig) -> None:
    # Run 1 finishes as spend passes the cap; run 2 never starts (and run 1's judging is refused too).
    def agent_priced(c: dict[str, Any]) -> None:
        c["prices_usd_per_mtok"]["<agent-model-id>"] = {"in": 0.0, "out": 1000.0}  # "a b" = $0.002
        c["run"].update(max_cost_usd=0.003, concurrency=1)

    edit_config(agent_priced)
    _, run_dir = run(bench_root, FakeProvider({"user_sim": ["bye <<END>>"] * 2, "agent": ["a b"] * 4, "judge": good_judge}), "--runs", "2")
    assert not (run_dir / "transcripts" / "baseline" / "p07_reassurance" / "run2.jsonl").exists()

    code = main(["judge", str(run_dir), "--max-cost-usd", "1.0"], provider=FakeProvider({"judge": good_judge}))

    assert code == 0
    assert judgement(run_dir, 1).exists()  # run 1 is judged now
    assert cost(run_dir)["status"] == "incomplete"  # run 2 never started


def test_all_re_judges_every_finished_conversation(bench_root: Path) -> None:
    code, run_dir = run(bench_root, FakeProvider({"user_sim": lambda r: "bye <<END>>", "agent": lambda r: "a reply", "judge": good_judge}), "--personas", "p07", "--runs", "2")
    assert code == 0 and cost(run_dir)["status"] == "complete"

    def strict_judge(request: ProviderRequest) -> str:
        reply = json.loads(good_judge(request))
        if "score" in reply and "id" in reply:
            reply["score"] = 2
        return json.dumps(reply)

    provider = FakeProvider({"judge": strict_judge})
    assert main(["judge", str(run_dir)], provider=provider) == 0
    assert provider.requests == []  # without --all: everything is already judged

    assert main(["judge", str(run_dir), "--all"], provider=provider) == 0
    for k in (1, 2):
        items = json.loads(judgement(run_dir, k).read_text())["items"]
        assert all(item["score"] == 2 for item in items)
    assert {r.role for r in provider.requests} == {"judge"}
    assert cost(run_dir)["status"] == "complete"

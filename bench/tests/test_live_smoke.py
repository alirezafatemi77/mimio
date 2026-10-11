"""Live smoke test: 1 persona x 1 run x 4 turns against the real provider (bench spec §17).

Opt-in only, never part of the default `pytest`. Run it from bench/ with a small cap you choose:

    BENCH_LIVE_MAX_COST_USD=0.05 .venv/bin/pytest -m live

It needs CHEAPERINFERENCE_API_KEY, and real model IDs and prices in bench.yaml (§19 open items).
"""

import json
import os
from pathlib import Path

import pytest
import yaml

from bench.cli import main

pytestmark = pytest.mark.live


def test_one_short_conversation_against_the_real_provider(bench_root: Path) -> None:
    cap = os.environ.get("BENCH_LIVE_MAX_COST_USD")
    if not cap:
        pytest.skip("set BENCH_LIVE_MAX_COST_USD to a small cap to run the live smoke test")
    config = yaml.safe_load((bench_root / "bench.yaml").read_text())
    if any(model.startswith("<") for model in config["models"].values()):
        pytest.fail("fill in real model IDs and prices in bench.yaml first (§19 open items)")
    config["run"].update(max_turns=4, max_cost_usd=float(cap))
    (bench_root / "bench.yaml").write_text(yaml.safe_dump(config))

    code = main(
        ["run", "--config", str(bench_root / "bench.yaml"), "--personas", "p07", "--runs", "1", "--label", "smoke"],
        provider=None,  # the real provider
    )

    assert code == 0
    (run_dir,) = (bench_root / "runs").glob("*_smoke")
    lines = [json.loads(line) for line in (run_dir / "transcripts/baseline/p07_reassurance/run1.jsonl").read_text().splitlines()]
    agent_replies = [m["text"] for m in lines if m["type"] == "message" and m["role"] == "agent"]
    assert agent_replies and all(reply.strip() for reply in agent_replies)
    assert lines[-1]["status"] == "complete"
    calls = [json.loads(line) for line in (run_dir / "calls.jsonl").read_text().splitlines()]
    assert all(c["returned_model"] and c["tokens_out"] > 0 for c in calls)
    print(f"\nsmoke run: {len(calls)} calls, ${sum(c['cost_usd'] for c in calls):.4f} of ${cap} cap, in {run_dir}")

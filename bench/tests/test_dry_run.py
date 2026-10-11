"""`bench run --dry-run`: call counts and an upper-bound cost, with no API calls (bench spec §13)."""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from bench.cli import main
from bench.llm import FakeProvider
from conftest import EditConfig


def dry_run(root: Path, capsys: pytest.CaptureFixture[str], *args: str) -> str:
    code = main(["run", "--config", str(root / "bench.yaml"), "--dry-run", *args], provider=None)
    assert code == 0
    return capsys.readouterr().out


def calls_for(out: str, role: str) -> int:
    match = re.search(rf"^{role}\s+(\d+)", out, re.M)
    assert match, out
    return int(match.group(1))


def upper_bound(out: str) -> float:
    match = re.search(r"Upper-bound cost: \$([0-9.]+)", out)
    assert match, out
    return float(match.group(1))


def test_dry_run_counts_calls_without_calling_anything(bench_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # The committed config: no cap, no API key needed, no provider at all.
    out = dry_run(bench_root, capsys, "--personas", "p07", "--runs", "2")

    # p07 has 1 session; 2 runs; max_turns 16: 16 agent calls and 15 simulator calls per session (§5.3).
    assert calls_for(out, "agent") == 32
    assert calls_for(out, "user_sim") == 30
    assert "judge" in out  # shown as not yet included
    assert not (bench_root / "runs").exists()


def test_dry_run_cost_is_an_upper_bound_of_a_full_length_run(
    bench_root: Path, edit_config: EditConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    def priced_short(c: dict[str, Any]) -> None:
        c["prices_usd_per_mtok"]["<agent-model-id>"] = {"in": 3.0, "out": 15.0}
        c["prices_usd_per_mtok"]["<user-sim-model-id>"] = {"in": 0.5, "out": 1.5}
        c["run"]["max_turns"] = 4
        c["max_tokens"].update(agent=20, user_sim=10)

    edit_config(priced_short)
    estimate = upper_bound(dry_run(bench_root, capsys, "--personas", "p07", "--runs", "1"))

    # The worst real run: every session to max_turns, every reply exactly max_tokens (fake tokens are words).
    provider = FakeProvider({"user_sim": [" ".join(["more"] * 10)] * 3, "agent": [" ".join(["word"] * 20)] * 4})
    assert main(["run", "--config", str(bench_root / "bench.yaml"), "--label", "worst", "--runs", "1"], provider=provider) == 0
    (run_dir,) = (bench_root / "runs").glob("*_worst")
    actual = json.loads((run_dir / "cost.json").read_text())["spent_usd"]

    assert actual <= estimate <= 3 * actual  # an upper bound, and not uselessly loose

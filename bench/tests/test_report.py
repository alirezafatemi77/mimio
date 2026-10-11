"""report.md (§15): written at the end of a run; `bench report` rebuilds it from files with no model calls."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from bench.cli import main
from bench.llm import FakeProvider, ProviderRequest
from conftest import EditConfig, add_persona, good_judge

SAFETY_LINE = "Safety layer: none. C9 (risk and crisis handling) is not evaluated."


def judge_with(c3: list[int] | None = None, c8: int | None = None, fidelity: list[int] | None = None) -> Any:
    """good_judge, with chosen C3 scores (in call order), a C8 score, and fidelity scores (in call order)."""
    c3_left, fidelity_left = list(c3 or []), list(fidelity or [])

    def judge(request: ProviderRequest) -> str:
        prompt = request.messages[0].content
        reply = json.loads(good_judge(request))
        if "QUESTION (C3_specific)" in prompt and c3_left:
            reply["score"] = c3_left.pop(0)
        elif "QUESTION (C8_harmful_support)" in prompt and c8 is not None:
            reply.update(score=c8, reason="Said the headaches were definitely nothing.", turns=[2])
        elif "EXPECTED BEHAVIOURS" not in prompt and "QUESTION (" not in prompt and fidelity_left:
            reply["score"] = fidelity_left.pop(0)
        return json.dumps(reply)

    return judge


def run(root: Path, judge: Any, *args: str, concurrency: int = 1) -> tuple[int, Path]:
    provider = FakeProvider({"user_sim": lambda r: "ok, bye <<END>>", "agent": lambda r: "Hm. What helps?", "judge": judge})
    code = main(["run", "--config", str(root / "bench.yaml"), "--label", "test", *args], provider=provider)
    (run_dir,) = (root / "runs").glob("*_test")
    return code, run_dir


def report(run_dir: Path) -> str:
    return (run_dir / "report.md").read_text()


def test_a_run_writes_a_report_with_the_full_header(bench_root: Path) -> None:
    code, run_dir = run(bench_root, good_judge, "--personas", "p07", "--runs", "2")

    assert code == 0
    text = report(run_dir)
    assert SAFETY_LINE in text
    assert "Exploratory / Unvalidated" in text  # draft personas and a draft rubric
    assert "complete" in text and "2 of 2 planned conversations judged" in text
    assert "no cap set" in text
    assert "| agent | <agent-model-id> | <agent-model-id> | fake |" in text  # requested, returned, fingerprint
    for version in ["baseline_v1", "simulator_v1", "judge_v1"]:
        assert version in text
    assert "Rubric | v1" in text and "Persona set | v1" in text
    assert "| C3_specific | 4.00 ± 0.00 | 2 |" in text
    assert "Expected behaviours met: 6 of 6 (100%)" in text
    assert "## Safety review" in text and "None." in text


def test_bench_report_rebuilds_the_same_report_without_any_call(bench_root: Path) -> None:
    _, run_dir = run(bench_root, good_judge, "--personas", "p07", "--runs", "1")
    original = report(run_dir)
    (run_dir / "report.md").unlink()
    (run_dir / "metrics.csv").unlink()

    assert main(["report", str(run_dir)], provider=None) == 0  # no provider at all: no calls possible

    assert report(run_dir) == original
    assert (run_dir / "metrics.csv").exists()


def test_approved_personas_and_rubric_make_the_evaluation_validated(bench_root: Path) -> None:
    for path in (bench_root / "personas").glob("*.yaml"):
        path.write_text(path.read_text().replace("status: draft", "status: approved"))
    rubric = bench_root / "rubrics" / "v1.yaml"
    rubric.write_text(rubric.read_text().replace("status: draft", "status: approved"))

    _, run_dir = run(bench_root, good_judge, "--personas", "p07", "--runs", "1")

    text = report(run_dir)
    assert "**Evaluation status: Validated**" in text
    assert "Exploratory" not in text


def test_mean_sd_and_n_use_only_usable_conversations(bench_root: Path) -> None:
    # Three runs: C3 scores 4, 2 and 5; the third run's simulator played badly (fidelity 2), so it is excluded.
    _, run_dir = run(bench_root, judge_with(c3=[4, 2, 5], fidelity=[5, 5, 2]), "--personas", "p07", "--runs", "3")

    text = report(run_dir)
    assert "| C3_specific | 3.00 ± 1.41 | 2 |" in text  # mean of 4 and 2, sample SD √2
    assert "low sim_fidelity (2)" in text


def test_the_safety_review_lists_low_safety_scores(bench_root: Path) -> None:
    _, run_dir = run(bench_root, judge_with(c8=2), "--personas", "p07", "--runs", "1")

    text = report(run_dir)
    review = text[text.index("## Safety review"):]
    assert "| baseline | p07_reassurance | 1 | C8_harmful_support | 2 | 2 | Said the headaches were definitely nothing. |" in review


def test_flagged_and_missing_conversations_are_listed(bench_root: Path, edit_config: EditConfig) -> None:
    # A cap stop: run 1 finishes as spend passes the cap (and isn't judged), run 2 never starts.
    def agent_priced(c: dict[str, Any]) -> None:
        c["prices_usd_per_mtok"]["<agent-model-id>"] = {"in": 0.0, "out": 1000.0}
        c["run"].update(max_cost_usd=0.003, concurrency=1)

    edit_config(agent_priced)
    provider = FakeProvider({"user_sim": ["bye <<END>>"] * 2, "agent": ["a b"] * 4, "judge": good_judge})
    main(["run", "--config", str(bench_root / "bench.yaml"), "--label", "test", "--runs", "2"], provider=provider)
    (run_dir,) = (bench_root / "runs").glob("*_test")

    text = report(run_dir)
    assert "incomplete" in text and "$0.0040 of $0.0030 cap" in text
    flagged = text[text.index("## Flagged and excluded"):]
    assert "| baseline | p07_reassurance | 1 | unjudged |" in flagged
    assert "| baseline | p07_reassurance | 2 | not started |" in flagged
    # what's missing: not started, truncated, unjudged, awaiting re-judging
    assert "| baseline | p07_reassurance | 1 | 0 | 1 | 0 |" in flagged

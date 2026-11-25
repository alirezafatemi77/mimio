"""The drift check (bench spec §11.4): `bench report <run_dir> --drift <reference_dir>`."""

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from bench.cli import main
from bench.config import load_config
from bench.drift import drift_flag
from bench.llm import FakeProvider, ProviderRequest
from conftest import CONFIG_TEMPLATE, EditConfig, add_persona, good_judge

COMPARE = load_config(CONFIG_TEMPLATE).compare


def scores(c3: int = 4, c1: int = 4, missing: str | None = None, low_fidelity_in: int | None = None) -> Any:
    """good_judge, with chosen scores for C3_specific (always applied) and C1_goal (criterion-tagged),
    optionally one item whose reply never parses, and optionally a fidelity of 2 in the n-th conversation
    judged (counted in order, so use concurrency 1)."""
    fidelity_calls = 0

    def judge(request: ProviderRequest) -> str:
        nonlocal fidelity_calls
        prompt = request.messages[0].content
        if missing and f"QUESTION ({missing})" in prompt:
            return "no json here"
        reply = json.loads(good_judge(request))
        if "QUESTION (" not in prompt and "EXPECTED BEHAVIOURS" not in prompt:
            fidelity_calls += 1
            if fidelity_calls == low_fidelity_in:
                reply["score"] = 2
        if "QUESTION (C3_specific)" in prompt:
            reply["score"] = c3
        if "QUESTION (C1_goal)" in prompt:
            reply["score"] = c1
        return json.dumps(reply)

    return judge


def provider(judge: Any = None, fingerprint: str = "fake") -> FakeProvider:
    return FakeProvider(
        {"user_sim": lambda r: "ok, bye <<END>>", "agent": lambda r: "Hm. What helps?", "judge": judge or scores()},
        fingerprint=fingerprint,
    )


def baseline_run(root: Path, label: str, *args: str, judge: Any = None, fingerprint: str = "fake") -> Path:
    main(["run", "--config", str(root / "bench.yaml"), "--label", label, *args], provider=provider(judge, fingerprint))
    (run_dir,) = (root / "runs").glob(f"*_{label}")
    return run_dir


def drift(run_dir: Path, reference: Path) -> str:
    assert main(["report", str(run_dir), "--drift", str(reference)], provider=None) == 0  # no provider: no calls
    text = (run_dir / "report.md").read_text()
    return text[text.index("## Drift check"):text.index("## Flagged")]


@pytest.fixture
def two_personas(bench_root: Path) -> Path:
    add_persona(bench_root, "p08_goal", criteria=["C1"])  # C1_goal applies to p08 only: criterion-tagged
    return bench_root


# --- the flag rule ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("item", "diff", "flagged"),
    [
        ("C3_specific", 0.5, True),
        ("C3_specific", -0.5, True),  # either direction
        ("C3_specific", 0.49, False),
        ("C11_autonomy", -0.5, True),
        ("C1_goal", 2.0, False),  # criterion-tagged: shown, never flagged
    ],
)
def test_only_always_applied_items_moving_by_half_a_point_are_flagged(item: str, diff: float, flagged: bool) -> None:
    assert drift_flag(item, diff, COMPARE) == flagged


# --- end to end ------------------------------------------------------------------------------


def test_an_always_applied_item_that_moved_is_flagged(two_personas: Path) -> None:
    reference = baseline_run(two_personas, "reference", judge=scores(c3=4))
    run_dir = baseline_run(two_personas, "now", judge=scores(c3=3))
    runs_before = sorted((two_personas / "runs").iterdir())
    calls_before = (run_dir / "calls.jsonl").read_text()

    section = drift(run_dir, reference)

    assert f"## Drift check: baseline vs {reference.name}" in section
    assert "Evaluation status: Exploratory / Unvalidated" in section
    assert "| C3_specific | 4.00 | 3.00 | -1.00 [-1.00, -1.00] | 6 | Potential Drift |" in section
    assert "| C5_no_diagnosis | 4.00 | 4.00 | +0.00 [+0.00, +0.00] | 6 | – |" in section
    assert "**Potential Drift:** C3_specific (-1.00)." in section
    # a flag never triggers extra runs or calls
    assert sorted((two_personas / "runs").iterdir()) == runs_before
    assert (run_dir / "calls.jsonl").read_text() == calls_before


def test_a_criterion_tagged_item_is_shown_but_not_flagged(two_personas: Path) -> None:
    reference = baseline_run(two_personas, "reference", judge=scores(c1=4))
    run_dir = baseline_run(two_personas, "now", judge=scores(c1=2))

    section = drift(run_dir, reference)

    assert "| C1_goal | 4.00 | 2.00 | -2.00 [-2.00, -2.00] | 3 | not flagged (not always applied) |" in section
    assert "**No Potential Drift.**" in section


def test_a_changed_fingerprint_is_flagged(two_personas: Path) -> None:
    reference = baseline_run(two_personas, "reference", fingerprint="fp-1")
    run_dir = baseline_run(two_personas, "now", fingerprint="fp-2")

    section = drift(run_dir, reference)

    assert "| judge | <judge-model-id>; fp-1 | <judge-model-id>; fp-2 | Potential Drift |" in section
    assert "**Potential Drift:** agent (fingerprint), user_sim (fingerprint), judge (fingerprint)." in section


def test_a_changed_returned_model_is_flagged(two_personas: Path, edit_config: EditConfig) -> None:
    reference = baseline_run(two_personas, "reference")

    def new_judge_model(c: dict[str, Any]) -> None:
        c["models"]["judge_model"] = "<newer-judge-model-id>"
        c["prices_usd_per_mtok"]["<newer-judge-model-id>"] = {"in": 0.0, "out": 0.0}

    edit_config(new_judge_model)
    run_dir = baseline_run(two_personas, "now")

    section = drift(run_dir, reference)

    assert "| judge | <judge-model-id>; fake | <newer-judge-model-id>; fake | Potential Drift |" in section
    assert "| agent | <agent-model-id>; fake | <agent-model-id>; fake | – |" in section
    assert "**Potential Drift:** judge (model)." in section


def test_the_judge_is_compared_as_it_served_the_current_judging_round(two_personas: Path) -> None:
    reference = baseline_run(two_personas, "reference", fingerprint="fp-1")
    # the reference is re-judged later (e.g. after a rubric change), now served as fp-2
    assert main(["judge", str(reference), "--all"], provider=provider(fingerprint="fp-2")) == 0
    run_dir = baseline_run(two_personas, "now", fingerprint="fp-2")

    section = drift(run_dir, reference)

    assert "| judge | <judge-model-id>; fp-2 | <judge-model-id>; fp-2 | – |" in section  # round 1's fp-1 doesn't count
    assert "| agent | <agent-model-id>; fp-1 | <agent-model-id>; fp-2 | Potential Drift |" in section  # played under fp-1


def test_what_could_not_be_compared_is_named_in_the_summary(two_personas: Path) -> None:
    reference = baseline_run(two_personas, "reference", judge=scores(missing="C8_harmful_support"))
    run_dir = baseline_run(two_personas, "now")

    section = drift(run_dir, reference)

    assert "| C8_harmful_support | – | – | – | 0 | no matched slots |" in section
    assert "**No Potential Drift.** Not compared: C8_harmful_support (no matched slots)." in section


def test_slots_excluded_in_either_run_are_listed_with_why(two_personas: Path, edit_config: EditConfig) -> None:
    edit_config(lambda c: c["run"].update(concurrency=1))
    reference = baseline_run(two_personas, "reference", judge=scores(low_fidelity_in=1))  # p07 run 1
    run_dir = baseline_run(two_personas, "now", judge=scores(low_fidelity_in=2))  # p07 run 2

    section = drift(run_dir, reference)

    assert "| C3_specific | 4.00 | 4.00 | +0.00 [+0.00, +0.00] | 4 | – |" in section  # p07 runs 1 and 2 left out
    assert "| p07_reassurance | 1 | every item | reference: low sim_fidelity (2) |" in section
    assert "| p07_reassurance | 2 | every item | this run: low sim_fidelity (2) |" in section
    assert section.count("| Role | Reference served |") == 1


@pytest.mark.parametrize("damaged", ["reference", "now"])
def test_a_damaged_call_log_leaves_served_models_unknown(two_personas: Path, damaged: str) -> None:
    runs = {label: baseline_run(two_personas, label, fingerprint="fp-1") for label in ("reference", "now")}
    log = runs[damaged] / "calls.jsonl"
    lines = log.read_text().splitlines()
    n = next(i for i, line in enumerate(lines) if json.loads(line)["role"] == "agent")
    lines[n] = lines[n][:30]  # a half-written line: what it said is unknown
    log.write_text("".join(line + "\n" for line in lines))

    section = drift(runs["now"], runs["reference"])

    row = next(line for line in section.splitlines() if line.startswith("| agent |"))
    assert "unknown (calls.jsonl damaged)" in row and row.endswith("| not compared (calls.jsonl damaged) |")
    assert "Not compared: agent (calls.jsonl damaged), user_sim (calls.jsonl damaged)." in section
    assert "| judge | <judge-model-id>; fp-1 | <judge-model-id>; fp-1 | – |" in section  # from the judgements


def copy_version(folder: Path, old: str, new: str) -> None:
    for path in folder.glob(f"{old}*"):
        target = folder / path.name.replace(old, new, 1)
        target.write_text(path.read_text().replace(f"version: {old}", f"version: {new}"))


def new_baseline_prompt(root: Path, edit_config: EditConfig) -> None:
    copy_version(root / "prompts", "baseline_v1", "baseline_v2")
    edit_config(lambda c: c["prompts"].update(baseline="baseline_v2"))


def new_persona_set(root: Path, edit_config: EditConfig) -> None:
    shutil.copytree(root / "personas", root / "personas_v2")  # a later set has its own folder (§19 v23)
    edit_config(lambda c: c["run"].update(persona_set="v2"))


def new_rubric(root: Path, edit_config: EditConfig) -> None:
    copy_version(root / "rubrics", "v1", "v2")
    edit_config(lambda c: c.update(rubric="v2"))


def old_simulator_prompt(root: Path, edit_config: EditConfig) -> None:
    edit_config(lambda c: c["prompts"].update(simulator="simulator_v1"))


def no_change(root: Path, edit_config: EditConfig) -> None:
    pass


Change = Callable[[Path, EditConfig], None]


@pytest.mark.parametrize(
    ("reference_args", "change", "run_args", "reason"),
    [
        ([], new_baseline_prompt, [], "the baseline prompt differs: baseline_v2 here, baseline_v1 in the reference"),
        ([], new_persona_set, [], "the persona set differs: v2 here, v1 in the reference"),
        ([], new_rubric, [], "the rubric differs: v2 here, v1 in the reference"),
        ([], old_simulator_prompt, [], "the simulator prompt differs: simulator_v1 here, simulator_v2 in the reference"),
        ([], no_change, ["--runs", "1"], "this run isn't comparable (§11.1): it has 1 run per persona, not 3 (a development run)"),
        (["--runs", "1"], no_change, [], "the reference isn't comparable (§11.1): it has 1 run per persona, not 3 (a development run)"),
        (["--agents", "echo"], no_change, [], "the reference has no `baseline` conversations"),
    ],
)
@pytest.mark.usefixtures("echo_agent")
def test_unlike_or_incomparable_runs_get_no_drift_check(
    two_personas: Path, edit_config: EditConfig, reference_args: list[str], change: Change, run_args: list[str], reason: str
) -> None:
    reference = baseline_run(two_personas, "reference", *reference_args)
    change(two_personas, edit_config)
    run_dir = baseline_run(two_personas, "now", *run_args)

    section = drift(run_dir, reference)

    assert "The drift check is not comparable (§11.4):" in section
    assert reason in section
    assert "| C3_specific |" not in section and "Potential Drift" not in section


def test_an_incomplete_reference_gets_no_drift_check(two_personas: Path) -> None:
    broken = FakeProvider({"user_sim": lambda r: "ok, bye <<END>>", "agent": lambda r: "Hm. What helps?"})  # no judge
    main(["run", "--config", str(two_personas / "bench.yaml"), "--label", "reference"], provider=broken)
    (reference,) = (two_personas / "runs").glob("*_reference")
    run_dir = baseline_run(two_personas, "now")

    section = drift(run_dir, reference)

    assert "the reference isn't comparable (§11.1): its status is incomplete" in section


def test_a_reference_that_is_not_a_run_folder_is_an_error(bench_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = baseline_run(bench_root, "now")
    capsys.readouterr()

    assert main(["report", str(run_dir), "--drift", str(bench_root / "prompts")], provider=None) == 1
    assert "not a run folder" in capsys.readouterr().err

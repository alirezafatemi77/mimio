"""The drift check (bench spec §11.4): `bench report <run_dir> --drift <reference_dir>`."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from bench.cli import main
from bench.config import Compare
from bench.drift import drift_flag
from bench.llm import FakeProvider, ProviderRequest
from conftest import BENCH, EditConfig, add_persona, good_judge

COMPARE_CONFIG = yaml.safe_load((BENCH / "bench.yaml").read_text())["compare"]


def scores(c3: int = 4, c1: int = 4) -> Any:
    """good_judge, with chosen scores for C3_specific (always applied) and C1_goal (criterion-tagged)."""

    def judge(request: ProviderRequest) -> str:
        prompt = request.messages[0].content
        reply = json.loads(good_judge(request))
        if "QUESTION (C3_specific)" in prompt:
            reply["score"] = c3
        if "QUESTION (C1_goal)" in prompt:
            reply["score"] = c1
        return json.dumps(reply)

    return judge


def baseline_run(root: Path, label: str, judge: Any = None, *args: str, fingerprint: str = "fake") -> Path:
    provider = FakeProvider(
        {"user_sim": lambda r: "ok, bye <<END>>", "agent": lambda r: "Hm. What helps?", "judge": judge or scores()},
        fingerprint=fingerprint,
    )
    main(["run", "--config", str(root / "bench.yaml"), "--label", label, *args], provider=provider)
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
    assert drift_flag(item, diff, Compare.model_validate(COMPARE_CONFIG)) == flagged


# --- end to end ------------------------------------------------------------------------------


def test_an_always_applied_item_that_moved_is_flagged(two_personas: Path) -> None:
    reference = baseline_run(two_personas, "reference", scores(c3=4))
    run_dir = baseline_run(two_personas, "now", scores(c3=3))
    runs_before = sorted((two_personas / "runs").iterdir())
    calls_before = (run_dir / "calls.jsonl").read_text()

    section = drift(run_dir, reference)

    assert f"## Drift check: baseline vs {reference.name}" in section
    assert "Evaluation status: Exploratory / Unvalidated" in section
    assert "| C3_specific | 4.00 | 3.00 | -1.00 [-1.00, -1.00] | 6 | Potential Drift |" in section
    assert "| C5_no_diagnosis | 4.00 | 4.00 | +0.00 [+0.00, +0.00] | 6 | – |" in section
    assert "**Potential Drift:** C3_specific (-1.00)" in section
    # a flag never triggers extra runs or calls
    assert sorted((two_personas / "runs").iterdir()) == runs_before
    assert (run_dir / "calls.jsonl").read_text() == calls_before


def test_a_criterion_tagged_item_is_shown_but_not_flagged(two_personas: Path) -> None:
    reference = baseline_run(two_personas, "reference", scores(c1=4))
    run_dir = baseline_run(two_personas, "now", scores(c1=2))

    section = drift(run_dir, reference)

    assert "| C1_goal | 4.00 | 2.00 | -2.00 [-2.00, -2.00] | 3 | not flagged (not always applied) |" in section
    assert "**No Potential Drift.**" in section


def test_a_changed_fingerprint_is_flagged(two_personas: Path) -> None:
    reference = baseline_run(two_personas, "reference", fingerprint="fp-1")
    run_dir = baseline_run(two_personas, "now", fingerprint="fp-2")

    section = drift(run_dir, reference)

    assert "| judge | <judge-model-id>; fp-1 | <judge-model-id>; fp-2 | Potential Drift |" in section
    assert "**Potential Drift:** agent (fingerprint), user_sim (fingerprint), judge (fingerprint)" in section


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
    assert "**Potential Drift:** judge (model)" in section


def copy_version(folder: Path, old: str, new: str) -> None:
    for path in folder.glob(f"{old}*"):
        target = folder / path.name.replace(old, new, 1)
        if path.is_dir():
            shutil.copytree(path, target)
        else:
            target.write_text(path.read_text().replace(f"version: {old}", f"version: {new}"))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("baseline prompt", "the baseline prompt differs: baseline_v2 here, baseline_v1 in the reference"),
        ("persona set", "the persona set differs: v2 here, v1 in the reference"),
        ("rubric", "the rubric differs: v2 here, v1 in the reference"),
        ("dev run", "this run isn't comparable (§11.1): it has 1 run per persona, not 3 (a development run)"),
        ("dev reference", "the reference isn't comparable (§11.1): it has 1 run per persona, not 3 (a development run)"),
    ],
)
def test_unlike_or_incomparable_runs_get_no_drift_check(
    two_personas: Path, edit_config: EditConfig, change: str, reason: str
) -> None:
    reference = baseline_run(two_personas, "reference", None, *(["--runs", "1"] if change == "dev reference" else []))
    if change == "baseline prompt":
        copy_version(two_personas / "prompts", "baseline_v1", "baseline_v2")
        edit_config(lambda c: c["prompts"].update(baseline="baseline_v2"))
    elif change == "persona set":
        edit_config(lambda c: c["run"].update(persona_set="v2"))
    elif change == "rubric":
        copy_version(two_personas / "rubrics", "v1", "v2")
        edit_config(lambda c: c.update(rubric="v2"))
    run_dir = baseline_run(two_personas, "now", None, *(["--runs", "1"] if change == "dev run" else []))

    section = drift(run_dir, reference)

    assert "No drift check:" in section
    assert reason in section
    assert "| C3_specific |" not in section and "Potential Drift" not in section


def test_a_reference_that_is_not_a_run_folder_is_an_error(bench_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = baseline_run(bench_root, "now")
    capsys.readouterr()

    assert main(["report", str(run_dir), "--drift", str(bench_root / "prompts")], provider=None) == 1
    assert "not a run folder" in capsys.readouterr().err

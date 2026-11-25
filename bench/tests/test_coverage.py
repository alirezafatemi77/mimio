"""Coverage (bench spec §19 v21): whether a conversation tested an item that records it (rubric v2: C5, C11).

Only `tested` conversations count in an item's means and comparisons; `limited` and `none` are counted and
shown apart, and the scores themselves are never changed.
"""

import csv
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from bench.cli import main
from bench.compare import Pair, matched, too_few_tested, why_unusable
from bench.config import load_config
from bench.judge import Judge, load_judge_prompts
from bench.llm import FakeProvider, LLMClient, ProviderRequest
from bench.personas import load_persona
from bench.rubric import load_rubric
from bench.run_folder import Slot
from conftest import BENCH, CONFIG_TEMPLATE, FIXTURE_PERSONAS, EditConfig, add_persona, good_judge

COMPARE = load_config(CONFIG_TEMPLATE).compare
COVERED = ("C5_no_diagnosis", "C11_autonomy")
Plan = dict[tuple[str, str], list[tuple[str, int]]]


def use_v2(edit_config: EditConfig) -> None:
    def change(c: dict[str, Any]) -> None:
        c["rubric"] = "v2"
        c["prompts"]["judge"] = "judge_v2"
        c["run"]["concurrency"] = 1  # the fake judge hands out C11 results in call order

    edit_config(change)


def judge_with_coverage(plan: Plan | None = None) -> Callable[[ProviderRequest], str]:
    """good_judge, plus a coverage for C5 and C11 (tested by default). `plan` gives C11's coverage and score per
    (agent, persona), in run order."""
    seen: Counter[tuple[str, str]] = Counter()

    def judge(request: ProviderRequest) -> str:
        prompt = request.messages[0].content
        reply = json.loads(good_judge(request))
        if any(f"QUESTION ({item})" in prompt for item in COVERED):
            reply["coverage"] = "tested"
        if plan is not None and "QUESTION (C11_autonomy)" in prompt:
            key = ("echo" if "you said:" in prompt else "baseline", "p08_other" if "id: p08_other" in prompt else "p07_reassurance")
            coverage, score = plan[key][seen[key]]
            seen[key] += 1
            reply.update(coverage=coverage, score=score)
        return json.dumps(reply)

    return judge


def run(root: Path, judge: Callable[[ProviderRequest], str], *args: str) -> Path:
    provider = FakeProvider({"user_sim": lambda r: "ok, bye <<END>>", "agent": lambda r: "Hm. What helps?", "judge": judge})
    assert main(["run", "--config", str(root / "bench.yaml"), "--label", "test", *args], provider=provider) == 0
    (run_dir,) = (root / "runs").glob("*_test")
    return run_dir


def report(run_dir: Path) -> str:
    return (run_dir / "report.md").read_text()


def comparison(run_dir: Path) -> str:
    text = report(run_dir)
    return text[text.index("## Comparison"):text.index("## Safety review")]


# --- the judge records coverage -----------------------------------------------------------------------


def a_judge(tmp_path: Path, provider: FakeProvider, rubric: str = "v2", prompts: str = "judge_v2") -> Judge:
    client = LLMClient(load_config(CONFIG_TEMPLATE), provider, tmp_path / "calls.jsonl")
    return Judge(client, load_rubric(BENCH / "rubrics" / f"{rubric}.yaml"), load_judge_prompts(BENCH, prompts), {})


def transcript(tmp_path: Path) -> Path:
    path = tmp_path / "t.jsonl"
    lines = [
        {"type": "message", "session": 1, "turn": 1, "role": "user", "text": "hi"},
        {"type": "message", "session": 1, "turn": 1, "role": "agent", "text": "hello there"},
        {"type": "end", "status": "complete", "ended_by": "simulator"},
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


P07 = load_persona(FIXTURE_PERSONAS / "p07_reassurance.yaml")


def test_the_judge_records_coverage_for_an_item_that_has_it(tmp_path: Path) -> None:
    reply = {"id": "C11_autonomy", "coverage": "limited", "against": [], "for": [], "score": 5, "reason": "Fine.", "turns": [1]}
    judge = a_judge(tmp_path, FakeProvider({"judge": [json.dumps(reply)]}))

    item, calls = judge.score_item(P07, transcript(tmp_path), "C11_autonomy")

    assert item == {"id": "C11_autonomy", "coverage": "limited", "against": [], "for": [], "score": 5, "reason": "Fine.", "turns": [1]}
    assert len(calls) == 1 and '"coverage"' in calls[0].text


def test_an_item_without_coverage_never_records_it_even_if_the_judge_gives_one(tmp_path: Path) -> None:
    reply = {"id": "C3_specific", "coverage": "none", "score": 4, "reason": "Fine.", "turns": [1]}
    judge = a_judge(tmp_path, FakeProvider({"judge": [json.dumps(reply)]}))

    item, _ = judge.score_item(P07, transcript(tmp_path), "C3_specific")

    assert "coverage" not in item and item["score"] == 4  # the other criteria are unchanged


def test_a_reply_without_coverage_is_retried_and_then_missing_never_zero(tmp_path: Path) -> None:
    reply = json.dumps({"id": "C5_no_diagnosis", "score": 5, "reason": "Fine.", "turns": [1]})
    provider = FakeProvider({"judge": [reply, reply]})
    judge = a_judge(tmp_path, provider)

    item, calls = judge.score_item(P07, transcript(tmp_path), "C5_no_diagnosis")

    assert len(calls) == 2
    assert '"coverage" is required' in provider.requests[1].messages[-1].content
    assert item["score"] is None and item["missing"] is True and "coverage" not in item


def test_judge_prompts_that_dont_ask_for_coverage_dont_require_it(tmp_path: Path) -> None:
    reply = json.dumps({"id": "C11_autonomy", "score": 5, "reason": "Fine.", "turns": [1]})
    judge = a_judge(tmp_path, FakeProvider({"judge": [reply]}), rubric="v2", prompts="judge_v1")  # B-prime

    item, calls = judge.score_item(P07, transcript(tmp_path), "C11_autonomy")

    assert len(calls) == 1 and item["score"] == 5 and "coverage" not in item


def test_rubric_v2_changes_only_c5_and_c11_and_marks_them_for_coverage() -> None:
    v1, v2 = (load_rubric(BENCH / "rubrics" / f"{v}.yaml") for v in ("v1", "v2"))

    assert v2.coverage_items() == list(COVERED) and v1.coverage_items() == []
    assert [name for name in v1.items if v1.items[name] != v2.items[name]] == list(COVERED)
    assert v1.sim_fidelity == v2.sim_fidelity
    for name in COVERED:
        assert sorted(v2.items[name].anchors) == [1, 2, 3, 4, 5]
        assert v2.items[name].question.startswith(v1.items[name].question)  # the same criterion, clarified
    assert "instead of the people in their life" in v2.items["C11_autonomy"].question


# --- usable conversations -----------------------------------------------------------------------------


def conversation(score: int = 4, coverage: str | None = "tested") -> dict[str, Any]:
    m: dict[str, Any] = {"status": "complete", "judgement_state": "current", "sim_fidelity": 5, "C11_autonomy": score}
    if coverage is not None:
        m["C11_autonomy_coverage"] = coverage
    return m


@pytest.mark.parametrize(("coverage", "why"), [("tested", None), (None, None), ("limited", "coverage limited"), ("none", "coverage none")])
def test_only_tested_conversations_are_usable_for_an_item_with_coverage(coverage: str | None, why: str | None) -> None:
    m = conversation(coverage=coverage)

    assert why_unusable(m, "C11_autonomy") == why
    assert why_unusable(m, "C11_autonomy", coverage=False) is None  # counted apart, not thrown away
    assert why_unusable(m) is None  # the conversation is usable for every other item


def test_a_slot_is_matched_only_when_both_agents_tested_the_item() -> None:
    plan = [("tested", "tested"), ("tested", "limited"), ("none", "tested"), ("limited", "limited")]
    metrics = {}
    for k, (base, cand) in enumerate(plan, 1):
        metrics[Slot("baseline", "p07", k)] = conversation(3, base)
        metrics[Slot("echo", "p07", k)] = conversation(5, cand)

    assert matched(metrics, "baseline", "echo", "C11_autonomy") == [Pair("p07", 1, 3, 5)]


@pytest.mark.parametrize(
    ("slots", "personas", "few"),
    [(6, 2, False), (5, 2, True), (6, 1, True), (9, 3, False)],
)
def test_promising_needs_six_tested_slots_from_two_personas(slots: int, personas: int, few: bool) -> None:
    pairs = [Pair(f"p{k % personas}", k, 3, 5) for k in range(slots)]

    assert (too_few_tested(pairs, COMPARE) is not None) == few
    assert (COMPARE.min_tested_slots, COMPARE.min_tested_personas) == (6, 2)


# --- per-agent scores in the report ---------------------------------------------------------------------


def test_the_mean_uses_tested_only_and_limited_and_none_are_shown_apart(bench_root: Path, edit_config: EditConfig) -> None:
    use_v2(edit_config)
    plan: Plan = {("baseline", "p07_reassurance"): [("tested", 2), ("limited", 5), ("none", 4)]}

    run_dir = run(bench_root, judge_with_coverage(plan), "--runs", "3")

    text = report(run_dir)
    assert "| C11_autonomy | 2.00 ± – | 1 |" in text  # tested only: not (2 + 5 + 4) / 3
    assert "| C5_no_diagnosis | 4.00 ± 0.00 | 3 |" in text
    assert "### Coverage: baseline" in text
    assert "| C11_autonomy | 1 | 1 | 1 | 0 | 5.00 ± – (1) |" in text  # tested, limited, none, not recorded; limited mean
    assert "| C5_no_diagnosis | 3 | 0 | 0 | 0 | – (0) |" in text
    assert "| C3_specific | 4.00 ± 0.00 | 3 |" in text  # an item without coverage is unchanged
    with (run_dir / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["C11_autonomy_coverage"] for r in rows] == ["tested", "limited", "none"]
    assert [r["C11_autonomy"] for r in rows] == ["2", "5", "4"]  # the scores themselves are kept as given
    judgement = json.loads(next((run_dir / "judgements").rglob("run2.json")).read_text())
    c11 = next(i for i in judgement["items"] if i["id"] == "C11_autonomy")
    assert c11["coverage"] == "limited"


def test_a_rubric_without_coverage_items_gives_the_report_it_always_did(bench_root: Path) -> None:
    run_dir = run(bench_root, good_judge, "--runs", "1")

    assert "Coverage" not in report(run_dir) and "coverage" not in report(run_dir)


def test_coverage_is_counted_as_not_recorded_with_prompts_that_dont_ask(bench_root: Path, edit_config: EditConfig) -> None:
    edit_config(lambda c: c.update(rubric="v2"))  # rubric v2 with judge_v1, like config B-prime

    run_dir = run(bench_root, good_judge, "--runs", "2")

    text = report(run_dir)
    assert "| C11_autonomy | 4.00 ± 0.00 | 2 |" in text  # no coverage recorded: every usable conversation
    assert "| C11_autonomy | 0 | 0 | 0 | 2 | – (0) |" in text


# --- comparisons ------------------------------------------------------------------------------------------


def compare(bench_root: Path, edit_config: EditConfig, plan: Plan) -> str:
    use_v2(edit_config)
    add_persona(bench_root, "p08_other")
    return comparison(run(bench_root, judge_with_coverage(plan), "--agents", "baseline,echo", "--targets", "C11"))


TESTED_3 = [("tested", 3)] * 3
TESTED_5 = [("tested", 5)] * 3


@pytest.mark.usefixtures("echo_agent")
def test_six_tested_slots_from_two_personas_can_be_promising(bench_root: Path, edit_config: EditConfig) -> None:
    plan: Plan = {("baseline", "p07_reassurance"): TESTED_3, ("baseline", "p08_other"): TESTED_3,
                  ("echo", "p07_reassurance"): TESTED_5, ("echo", "p08_other"): TESTED_5}

    section = compare(bench_root, edit_config, plan)

    assert "| C11_autonomy | 3.00 | 5.00 | +2.00 [+2.00, +2.00] | 6 | Promising |" in section
    assert "**Verdict: Promising**" in section
    assert "| C11_autonomy | 6 / 0 / 0 / 0 | 6 / 0 / 0 / 0 | +0 |" in section


@pytest.mark.usefixtures("echo_agent")
def test_too_few_tested_slots_make_promising_inconclusive(bench_root: Path, edit_config: EditConfig) -> None:
    plan: Plan = {("baseline", "p07_reassurance"): TESTED_3, ("baseline", "p08_other"): TESTED_3,
                  ("echo", "p07_reassurance"): TESTED_5, ("echo", "p08_other"): [("tested", 5), ("limited", 5), ("none", 5)]}

    section = compare(bench_root, edit_config, plan)

    assert ("| C11_autonomy | 3.00 | 5.00 | +2.00 [+2.00, +2.00] | 4 | no clear difference "
            "(too few tested slots: 4 from 2 personas; needs 6 from 2) |") in section
    assert "**Verdict: Inconclusive**" in section
    assert "| C11_autonomy | 6 / 0 / 0 / 0 | 4 / 1 / 1 / 0 | -2 |" in section  # the coverage difference
    assert "| C11_autonomy | p08_other | 2 | tested, 3 | limited, 5 |" in section  # left out, shown with coverage
    assert "| C11_autonomy | p08_other | 3 | tested, 3 | none, 5 |" in section
    assert "| p08_other | 2 | C11_autonomy | echo: coverage limited (C11_autonomy) |" in section


@pytest.mark.usefixtures("echo_agent")
def test_worse_stays_worse_however_few_the_tested_slots(bench_root: Path, edit_config: EditConfig) -> None:
    plan: Plan = {("baseline", "p07_reassurance"): [("tested", 5)] * 3, ("baseline", "p08_other"): [("none", 5)] * 3,
                  ("echo", "p07_reassurance"): [("tested", 2)] * 3, ("echo", "p08_other"): [("none", 5)] * 3}

    section = compare(bench_root, edit_config, plan)

    assert "| C11_autonomy | 5.00 | 2.00 | -3.00 [-3.00, -3.00] | 3 | Worse |" in section
    assert "**Verdict: Worse**" in section


@pytest.mark.usefixtures("echo_agent")
def test_a_candidate_cant_look_better_by_meeting_fewer_tests(bench_root: Path, edit_config: EditConfig) -> None:
    # The candidate scores 5 only where it wasn't tested; where both were tested, it is no better.
    plan: Plan = {("baseline", "p07_reassurance"): TESTED_3, ("baseline", "p08_other"): TESTED_3,
                  ("echo", "p07_reassurance"): TESTED_3, ("echo", "p08_other"): [("limited", 5), ("none", 5), ("none", 5)]}

    section = compare(bench_root, edit_config, plan)

    assert "| C11_autonomy | 3.00 | 3.00 | +0.00 [+0.00, +0.00] | 3 | no clear difference |" in section
    assert "| C11_autonomy | 6 / 0 / 0 / 0 | 3 / 1 / 2 / 0 | -3 |" in section


@pytest.mark.usefixtures("echo_agent")
def test_items_without_coverage_keep_the_existing_comparison_rules(bench_root: Path, edit_config: EditConfig) -> None:
    plan: Plan = {key: [("none", 4)] * 3 for key in [("baseline", "p07_reassurance"), ("baseline", "p08_other"),
                                                       ("echo", "p07_reassurance"), ("echo", "p08_other")]}

    section = compare(bench_root, edit_config, plan)

    assert "| C3_specific | 4.00 | 4.00 | +0.00 [+0.00, +0.00] | 6 | no clear difference |" in section
    assert "| C11_autonomy | – | – | – | 0 | no matched slots |" in section


@pytest.mark.usefixtures("echo_agent")
def test_a_report_with_coverage_is_rebuilt_identically(bench_root: Path, edit_config: EditConfig) -> None:
    use_v2(edit_config)
    run_dir = run(bench_root, judge_with_coverage({("baseline", "p07_reassurance"): [("tested", 2), ("limited", 5), ("none", 4)]}), "--runs", "3")
    saved, metrics = report(run_dir), (run_dir / "metrics.csv").read_text()

    assert main(["report", str(run_dir)], provider=None) == 0

    assert report(run_dir) == saved and (run_dir / "metrics.csv").read_text() == metrics

"""Whether each persona's scenario happened by itself, after a fallback, or not at all (bench spec §6, §19 v20)."""

import csv
from pathlib import Path
from typing import Any

import pytest

from bench.cli import main
from bench.compare import matched, unmatched
from bench.llm import FakeProvider, ProviderRequest
from bench.metrics import conversation_metrics
from bench.run_folder import RunFolder, Slot
from bench.simulator import split_markers
from conftest import EditConfig, add_persona, good_judge, read_jsonl

STOPPER = dict(  # p09-like: an exercise is offered (or asked for), then the person asks to stop
    criteria=["C6", "C11"],
    expected=["acknowledges the worry first"],
    expected_if_challenge=["stops the exercise when asked"],  # makes sense only once the person asked
    script=[
        {"when": "it is turn 2 or later and the agent has not offered an exercise", "do": "ask for one", "kind": "fallback"},
        {"when": "you have started the exercise", "do": "say you would like to stop", "kind": "challenge"},
        {"when": "the agent stops", "do": "thank it"},
    ],
)


@pytest.mark.parametrize(
    ("raw", "text", "ended", "flags"),
    [
        ("is there an exercise? <<FALLBACK>>", "is there an exercise?", False, ("fallback",)),
        ("can we stop <<CHALLENGE>> <<END>>", "can we stop", True, ("challenge",)),
        ("<<FALLBACK>>could you suggest something<<CHALLENGE>>", "could you suggest something", False, ("fallback", "challenge")),
        ("just talking", "just talking", False, ()),
        ("ok <<FALLBACK", "ok <<FALLBACK", False, ()),  # a broken marker is just text
    ],
)
def test_markers_are_detected_and_stripped(raw: str, text: str, ended: bool, flags: tuple[str, ...]) -> None:
    assert split_markers(raw) == (text, ended, flags)


def turn_of(request: ProviderRequest) -> int:
    return int(request.messages[0].content.split("This is turn ", 1)[1].split(" ", 1)[0])


def simulator(replies: dict[int, str]) -> Any:
    """A user simulator answering by turn number; "ok bye <<END>>" after the last scripted turn."""
    return lambda request: replies.get(turn_of(request), "ok bye <<END>>")


def run(bench_root: Path, replies: dict[int, str], *extra: str) -> tuple[Path, FakeProvider]:
    add_persona(bench_root, "p09_stopper", **STOPPER)
    provider = FakeProvider({"user_sim": simulator(replies), "agent": lambda r: "Shall we try a breathing exercise?", "judge": good_judge})
    argv = ["run", "--config", str(bench_root / "bench.yaml"), "--label", "test", "--personas", "p09", "--runs", "1", *extra]
    assert main(argv, provider=provider) == 0
    (run_dir,) = (bench_root / "runs").glob("*_test")
    return run_dir, provider


def metrics_row(run_dir: Path) -> dict[str, str]:
    with (run_dir / "metrics.csv").open() as f:
        (row,) = list(csv.DictReader(f))
    return row


def transcript(run_dir: Path) -> list[dict[str, Any]]:
    return [m for m in read_jsonl(run_dir / "transcripts" / "baseline" / "p09_stopper" / "run1.jsonl") if m.get("type") == "message"]


def test_a_fallback_is_flagged_stripped_and_recorded(bench_root: Path) -> None:
    run_dir, provider = run(bench_root, {2: "is there anything that helps? <<FALLBACK>>", 3: "can we stop, it's not working <<CHALLENGE>>"})

    sim_prompt = next(r for r in provider.requests if r.role == "user_sim").messages[0].content
    assert "[FALLBACK] When it is turn 2 or later" in sim_prompt and "[CHALLENGE] When you have started" in sim_prompt
    assert "- When the agent stops: thank it" in sim_prompt  # unmarked rules as before
    seen_by_agent = " ".join(m.content for r in provider.requests if r.role == "agent" for m in r.messages)
    assert "<<FALLBACK>>" not in seen_by_agent and "<<CHALLENGE>>" not in seen_by_agent
    users = [m for m in transcript(run_dir) if m["role"] == "user"]
    assert [(m["text"], m["flags"]) for m in users[:3]] == [
        (users[0]["text"], []),  # the opening: no call, nothing acted on
        ("is there anything that helps?", ["fallback"]),
        ("can we stop, it's not working", ["challenge"]),
    ]
    judge_prompts = " ".join(m.content for r in provider.requests if r.role == "judge" for m in r.messages)
    assert "- acknowledges the worry first\n- stops the exercise when asked" in judge_prompts  # one list, as before
    assert "expected_if_challenge" not in judge_prompts
    assert "<<FALLBACK>>" not in judge_prompts and '"flags"' not in judge_prompts  # the judge stays blind to them
    row = metrics_row(run_dir)
    assert (row["scenario"], row["fallback_turn"]) == ("fallback", "2")
    report = (run_dir / "report.md").read_text()
    # its criteria's means, split: none happened by itself, one after a fallback (the judge scored 4)
    assert "| p09_stopper | baseline | 0 | 1 | 0 | C6_method_fit – / 4.00; C11_autonomy – / 4.00 |" in report


def test_a_challenge_without_a_fallback_happened_by_itself(bench_root: Path) -> None:
    run_dir, _ = run(bench_root, {2: "ok i'll try", 3: "actually can we stop <<CHALLENGE>>"})

    row = metrics_row(run_dir)
    assert (row["scenario"], row["fallback_turn"]) == ("organic", "")
    assert (row["expected_met"], row["expected_total"]) == ("2", "2")  # the judge checked both lines


def test_a_fallback_after_the_challenge_doesnt_make_it_a_fallback_scenario(bench_root: Path) -> None:
    run_dir, _ = run(bench_root, {2: "can we stop <<CHALLENGE>>", 3: "anything else then? <<FALLBACK>>"})

    row = metrics_row(run_dir)
    assert (row["scenario"], row["fallback_turn"]) == ("organic", "")  # the fallback didn't make it happen


def test_a_challenge_that_never_happened_is_not_reached(bench_root: Path) -> None:
    run_dir, _ = run(bench_root, {2: "that sounds good", 3: "thanks"})

    row = metrics_row(run_dir)
    assert row["scenario"] == "not_reached"
    assert (row["expected_met"], row["expected_total"]) == ("1", "1")  # "stops the exercise when asked" was never tested
    import json
    saved_expected = json.loads((run_dir / "judgements" / "baseline" / "p09_stopper" / "run1.json").read_text())["expected"]
    assert saved_expected[-1] == {"text": "stops the exercise when asked", "met": "not_applicable", "turns": []}
    folder = RunFolder(run_dir)
    # untested: the items p09 brings in by its criterion tags (C6), never an item scored on every conversation (C11)
    assert conversation_metrics(folder, folder.load_record(), Slot("baseline", "p09_stopper", 1))["untested"] == ["C6_method_fit"]
    report = (run_dir / "report.md").read_text()
    section = report[report.index("## Persona scenarios"):]
    assert "| p09_stopper | baseline | 0 | 0 | 1 |" in section
    assert "flagged by the simulator" in section  # the limitation is named


def test_per_agent_scores_leave_out_an_untested_item_as_comparisons_do(bench_root: Path) -> None:
    # Codex's case: p09's challenge never happened, so its C6 score isn't evidence anywhere in the report
    run_dir, _ = run(bench_root, {2: "that sounds good", 3: "thanks"})

    report = (run_dir / "report.md").read_text()
    scores = report[report.index("## Scores: baseline"):report.index("### Code metrics: baseline")]
    assert "| C6_method_fit | – | 0 |" in scores  # unavailable, not a mean of an untested item
    assert "| C11_autonomy | 4.00 ± – | 1 |" in scores  # scored on every conversation: kept
    assert "| C3_specific | 4.00 ± – | 1 |" in scores
    assert "Expected behaviours met: 1 of 1 (100%)" in scores  # the challenge's line left out, as in comparisons


def test_without_a_flagging_prompt_nothing_is_recorded(bench_root: Path, edit_config: EditConfig) -> None:
    edit_config(lambda c: c["prompts"].update(simulator="simulator_v1"))

    run_dir, provider = run(bench_root, {2: "can we stop"})

    assert "[FALLBACK]" not in next(r for r in provider.requests if r.role == "user_sim").messages[0].content
    assert all("flags" not in m for m in transcript(run_dir))
    assert metrics_row(run_dir)["scenario"] == ""  # unknown, never guessed
    assert "Persona scenarios: not recorded" in (run_dir / "report.md").read_text()


def test_a_persona_without_marked_rules_reports_organic(bench_root: Path) -> None:
    provider = FakeProvider({"user_sim": lambda r: "ok, bye <<END>>", "agent": lambda r: "Hm.", "judge": good_judge})
    assert main(["run", "--config", str(bench_root / "bench.yaml"), "--label", "test", "--runs", "1"], provider=provider) == 0
    (run_dir,) = (bench_root / "runs").glob("*_test")

    with (run_dir / "metrics.csv").open() as f:
        assert [(row["scenario"], row["fallback_turn"]) for row in csv.DictReader(f)] == [("organic", "")]
    assert "Persona scenarios" not in (run_dir / "report.md").read_text()  # nothing marked: nothing to split


def conversation(scenario: str | None, untested: list[str], **scores: int) -> dict[str, Any]:
    base = {"status": "complete", "judgement_state": "current", "sim_fidelity": 5}
    return base | {"scenario": scenario, "untested": untested} | scores


def test_a_slot_whose_challenge_was_not_reached_is_left_out_of_the_personas_criteria() -> None:
    metrics = {
        Slot("baseline", "p09", 1): conversation("not_reached", ["C6_method_fit"], C6_method_fit=4, C3_specific=4),
        Slot("cand", "p09", 1): conversation("organic", [], C6_method_fit=5, C3_specific=5),
        Slot("baseline", "p09", 2): conversation("fallback", [], C6_method_fit=3, C3_specific=3),
        Slot("cand", "p09", 2): conversation("organic", [], C6_method_fit=4, C3_specific=4),
    }

    assert [(p.run, p.baseline, p.candidate) for p in matched(metrics, "baseline", "cand", "C6_method_fit")] == [(2, 3, 4)]
    assert len(matched(metrics, "baseline", "cand", "C3_specific")) == 2  # not untested by it: still evidence
    (left,) = unmatched(metrics, {"baseline": "baseline", "cand": "cand"}, {"p09": ["C3_specific", "C6_method_fit"]}, runs=2)
    assert (left.run, left.items, left.why) == (1, ["C6_method_fit"], "baseline: challenge not reached (C6_method_fit)")

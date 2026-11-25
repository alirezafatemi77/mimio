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


def finished_run(root: Path, runs: str = "2") -> Path:
    code, run_dir = run(root, FakeProvider({"user_sim": lambda r: "bye <<END>>", "agent": lambda r: "a reply", "judge": good_judge}), "--personas", "p07", "--runs", runs)
    assert code == 0 and cost(run_dir)["status"] == "complete"
    return run_dir


def add_rubric_v2(root: Path) -> None:
    import yaml

    rubric = yaml.safe_load((root / "rubrics" / "v1.yaml").read_text())
    rubric["version"] = "v2"
    rubric["items"]["C3_specific"]["question"] = "Were reflections specific to this person (v2 wording)?"
    (root / "rubrics" / "v2.yaml").write_text(yaml.safe_dump(rubric, sort_keys=False))


def test_all_can_re_judge_under_a_new_rubric(bench_root: Path) -> None:
    run_dir = finished_run(bench_root)
    add_rubric_v2(bench_root)

    provider = FakeProvider({"judge": good_judge})
    code = main(["judge", str(run_dir), "--all", "--rubric", "v2"], provider=provider)

    assert code == 0
    assert any("(v2 wording)" in r.messages[0].content for r in provider.requests)
    for k in (1, 2):
        assert json.loads(judgement(run_dir, k).read_text())["rubric"] == "v2"
    saved = yaml_load(run_dir / "config.yaml")
    assert saved["config"]["rubric"] == "v2"  # the run is now judged under v2
    (entry,) = saved["judging"]  # and the judge command is on record
    assert entry["rubric"] == "v2" and entry["all"] is True and entry["git"]["commit"]
    assert cost(run_dir)["status"] == "complete"


def test_a_new_rubric_needs_all(bench_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = finished_run(bench_root, runs="1")
    add_rubric_v2(bench_root)

    code = main(["judge", str(run_dir), "--rubric", "v2"], provider=FakeProvider({"judge": good_judge}))

    assert code != 0
    assert "--all" in capsys.readouterr().err


def test_a_stopped_re_judge_leaves_the_run_incomplete_until_finished(
    bench_root: Path, edit_config: EditConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    edit_config(lambda c: c["run"].update(concurrency=1))  # one conversation judged at a time: a clean break point
    run_dir = finished_run(bench_root)
    add_rubric_v2(bench_root)
    calls: list[int] = []

    def breaks_after_first_conversation(request: ProviderRequest) -> str:
        calls.append(1)
        if len(calls) > len(["C3", "C5", "C8", "C11", "expected", "fidelity"]):
            raise RuntimeError("judge provider down")
        return good_judge(request)

    code = main(["judge", str(run_dir), "--all", "--rubric", "v2"], provider=FakeProvider({"judge": breaks_after_first_conversation}))

    assert code != 0
    out = capsys.readouterr()
    assert "Run status: incomplete" in out.err + out.out  # the counts, even when judging stopped
    versions = sorted(json.loads(judgement(run_dir, k).read_text())["rubric"] for k in (1, 2))
    assert versions == ["v1", "v2"]  # one re-judged, one still under the old rubric...
    assert cost(run_dir)["status"] == "incomplete"  # ...so the run is not complete

    assert main(["judge", str(run_dir)], provider=FakeProvider({"judge": good_judge})) == 0  # finish it
    assert all(json.loads(judgement(run_dir, k).read_text())["rubric"] == "v2" for k in (1, 2))
    assert cost(run_dir)["status"] == "complete"


def test_judging_uses_the_personas_the_run_used(bench_root: Path) -> None:
    run_dir = finished_run(bench_root, runs="1")
    persona_file = bench_root / "personas" / "p07_reassurance.yaml"
    persona_file.write_text(persona_file.read_text().replace("gently notices the repeated", "EDITED LATER:"))

    provider = FakeProvider({"judge": good_judge})
    assert main(["judge", str(run_dir), "--all"], provider=provider) == 0

    prompts = " ".join(r.messages[0].content for r in provider.requests)
    assert "gently notices the repeated reassurance-seeking" in prompts
    assert "EDITED LATER" not in prompts


def test_a_half_written_last_line_counts_as_truncated(bench_root: Path) -> None:
    run_dir = finished_run(bench_root, runs="1")
    transcript = run_dir / "transcripts" / "baseline" / "p07_reassurance" / "run1.jsonl"
    lines = transcript.read_text().splitlines()
    transcript.write_text("\n".join(lines[:-1]) + '\n{"type": "end", "sta')  # a crash mid-write

    code = main(["judge", str(run_dir)], provider=FakeProvider({"judge": good_judge}))

    assert code == 0
    assert cost(run_dir)["status"] == "incomplete"


def test_a_run_still_running_is_not_judged_unless_forced(bench_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = finished_run(bench_root, runs="1")
    data = cost(run_dir)
    data["status"] = "running"  # another command is writing this folder (or crashed hard)
    (run_dir / "cost.json").write_text(json.dumps(data))

    assert main(["judge", str(run_dir), "--all"], provider=FakeProvider({"judge": good_judge})) != 0
    assert "--force" in capsys.readouterr().err

    assert main(["judge", str(run_dir), "--all", "--force"], provider=FakeProvider({"judge": good_judge})) == 0
    assert cost(run_dir)["status"] == "complete"


def test_judge_works_from_inside_the_run_folder(bench_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = finished_run(bench_root, runs="1")
    monkeypatch.chdir(run_dir)

    assert main(["judge", ".", "--all"], provider=FakeProvider({"judge": good_judge})) == 0


def yaml_load(path: Path) -> dict[str, Any]:
    import yaml

    data: dict[str, Any] = yaml.safe_load(path.read_text())
    return data


# --- Codex review: interrupted re-judging --------------------------------------------


def breaks_after(conversations: int) -> tuple[Any, list[int]]:
    calls: list[int] = []
    per_conversation = 6  # p07: 4 always-items, expected lines, fidelity

    def judge(request: ProviderRequest) -> str:
        calls.append(1)
        if len(calls) > conversations * per_conversation:
            raise RuntimeError("judge provider down")
        return good_judge(request)

    return judge, calls


def test_an_interrupted_re_judge_under_the_same_rubric_keeps_the_run_incomplete(
    bench_root: Path, edit_config: EditConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    edit_config(lambda c: c["run"].update(concurrency=1))
    run_dir = finished_run(bench_root)  # 2 conversations, judged
    judge, _ = breaks_after(conversations=1)

    code = main(["judge", str(run_dir), "--all"], provider=FakeProvider({"judge": judge}))

    assert code != 0
    # one conversation was re-judged; the other still has its old judgement, which must not count
    assert cost(run_dir)["status"] == "incomplete"
    out = capsys.readouterr()
    assert "1 awaiting re-judging" in out.err + out.out


def test_an_interrupted_re_judge_resumes_without_repeating_work(bench_root: Path, edit_config: EditConfig) -> None:
    edit_config(lambda c: c["run"].update(concurrency=1))
    run_dir = finished_run(bench_root)
    judge, _ = breaks_after(conversations=1)
    main(["judge", str(run_dir), "--all"], provider=FakeProvider({"judge": judge}))

    resume = FakeProvider({"judge": good_judge})
    code = main(["judge", str(run_dir)], provider=resume)  # plain `bench judge` finishes the re-judge

    assert code == 0
    assert len(resume.requests) == 6  # only the conversation still awaiting re-judging
    assert cost(run_dir)["status"] == "complete"


# --- Codex review: recovering spend after a crash --------------------------------------


def priced_finished_run(root: Path, edit_config: EditConfig) -> tuple[Path, float]:
    def priced(c: dict[str, Any]) -> None:
        c["prices_usd_per_mtok"]["<agent-model-id>"] = {"in": 0.0, "out": 1000.0}  # "a b" = $0.002 a call
        c["prices_usd_per_mtok"]["<judge-model-id>"] = {"in": 0.0, "out": 1000.0}

    edit_config(priced)
    code, run_dir = run(root, FakeProvider({"user_sim": lambda r: "bye <<END>>", "agent": lambda r: "a b", "judge": good_judge}), "--personas", "p07", "--runs", "1")
    assert code == 0
    logged = sum(c.get("cost_usd", 0) for c in read_jsonl(run_dir / "calls.jsonl"))
    assert logged > 0
    return run_dir, logged


def judge_again_with_cap_just_above(run_dir: Path, spent: float) -> tuple[int, FakeProvider]:
    # A cap just above what the run already spent: one more judge call must be refused if spend is known.
    provider = FakeProvider({"judge": lambda r: good_judge(r) + " " + " ".join(["note"] * 50)})
    code = main(["judge", str(run_dir), "--all", "--force", "--max-cost-usd", f"{spent + 0.0001:.6f}"], provider=provider)
    return code, provider


@pytest.mark.parametrize("damage", ["missing", "malformed", "behind"])
def test_spend_is_recovered_from_the_call_log(
    bench_root: Path, edit_config: EditConfig, capsys: pytest.CaptureFixture[str], damage: str
) -> None:
    run_dir, logged = priced_finished_run(bench_root, edit_config)
    cost_file = run_dir / "cost.json"
    if damage == "missing":
        cost_file.unlink()
    elif damage == "malformed":
        cost_file.write_text('{"status": "runn')
    else:  # a crash after a call was logged but before cost.json caught up
        data = cost(run_dir)
        data["by_role"]["judge"] = {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0}
        data["spent_usd"] = data["by_role"]["agent"]["cost_usd"]
        cost_file.write_text(json.dumps(data))

    code, provider = judge_again_with_cap_just_above(run_dir, logged)

    assert code != 0
    assert "spending cap" in capsys.readouterr().err
    assert len(provider.requests) <= 1  # the recovered spend counts: at most the one call already admitted
    assert cost(run_dir)["spent_usd"] >= logged  # never reset to less than the log shows


@pytest.mark.parametrize("damage", ["half_line", "log_missing", "log_behind"])
def test_spend_that_cannot_be_reconstructed_fails_closed(
    bench_root: Path, edit_config: EditConfig, capsys: pytest.CaptureFixture[str], damage: str
) -> None:
    run_dir, _ = priced_finished_run(bench_root, edit_config)
    log = run_dir / "calls.jsonl"
    if damage == "half_line":  # a crash while a call was being logged: its cost is unknown
        log.write_text(log.read_text() + '{"role": "judge", "cost_')
    elif damage == "log_missing":
        log.unlink()
    else:  # cost.json shows more than the log: log lines were lost
        lines = log.read_text().splitlines()
        log.write_text("\n".join(lines[:-2]) + "\n")

    provider = FakeProvider({"judge": good_judge})
    code = main(["judge", str(run_dir), "--all", "--force", "--max-cost-usd", "100"], provider=provider)

    assert code != 0
    assert provider.requests == []  # fail closed: no API call at all
    assert "spend" in capsys.readouterr().err.lower()


def test_judge_prompts_and_judge_model_flags_require_all(bench_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = finished_run(bench_root, runs="1")

    assert main(["judge", str(run_dir), "--judge-prompts", "judge_v2"], provider=FakeProvider({"judge": good_judge})) != 0
    assert "--all" in capsys.readouterr().err

    assert main(["judge", str(run_dir), "--judge-model", "alt-judge"], provider=FakeProvider({"judge": good_judge})) != 0
    assert "--all" in capsys.readouterr().err


def test_all_can_switch_judge_prompts_and_judge_model(bench_root: Path, edit_config: EditConfig) -> None:
    run_dir = finished_run(bench_root, runs="1")
    edit_config(lambda c: c["prices_usd_per_mtok"].update({"alt-judge": {"in": 1.0, "out": 2.0}}))

    def v2_judge(request: ProviderRequest) -> str:
        reply = json.loads(good_judge(request))
        prompt = request.messages[0].content
        if "QUESTION (C5_no_diagnosis)" in prompt or "QUESTION (C11_autonomy)" in prompt:
            reply.update(coverage="tested", against=[], **{"for": []})
        return json.dumps(reply)

    provider = FakeProvider({"judge": v2_judge})
    code = main(
        ["judge", str(run_dir), "--all", "--rubric", "v2", "--judge-prompts", "judge_v2", "--judge-model", "alt-judge"],
        provider=provider,
    )

    assert code == 0
    assert {r.model for r in provider.requests} == {"alt-judge"}
    assert any("Work in this order" in r.messages[0].content for r in provider.requests)
    saved_judgement = json.loads(judgement(run_dir, 1).read_text())
    assert (saved_judgement["rubric"], saved_judgement["judge_prompts"]) == ("v2", "judge_v2")
    saved_cfg = yaml_load(run_dir / "config.yaml")
    assert saved_cfg["config"]["prompts"]["judge"] == "judge_v2"
    assert saved_cfg["config"]["models"]["judge_model"] == "alt-judge"
    assert saved_cfg["config"]["prices_usd_per_mtok"]["alt-judge"] == {"in": 1.0, "out": 2.0}
    (entry,) = saved_cfg["judging"]
    assert entry["judge_prompts"] == "judge_v2" and entry["judge_model"] == "alt-judge"


def test_missing_prompts_or_unpriced_model_fails_before_new_round(bench_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = finished_run(bench_root, runs="1")

    assert main(["judge", str(run_dir), "--all", "--judge-prompts", "judge_v99"], provider=FakeProvider({})) == 1
    assert "judge_v99" in capsys.readouterr().err
    assert yaml_load(run_dir / "config.yaml")["judgement_round"] == 1

    assert main(["judge", str(run_dir), "--all", "--judge-model", "unpriced-model"], provider=FakeProvider({})) == 1
    assert "no price for model 'unpriced-model'" in capsys.readouterr().err
    assert yaml_load(run_dir / "config.yaml")["judgement_round"] == 1

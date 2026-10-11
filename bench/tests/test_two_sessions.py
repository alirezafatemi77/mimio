"""Two-session personas: session 2 one week later, with session 1 in context (bench spec §6, §8)."""

from pathlib import Path

import pytest

from bench.agents.baseline import BaselineAgent
from bench.cli import main
from bench.config import load_config
from bench.llm import FakeProvider, LLMClient
from conftest import EchoAgent, RETURNING_PERSONA, add_persona, good_judge, only_returning_persona, read_jsonl

BENCH = Path(__file__).parents[1]
HEADING = "Earlier conversation with this person, one week ago"


def test_the_baseline_sees_session_1_in_session_2(tmp_path: Path) -> None:
    config = load_config(BENCH / "bench.yaml")
    provider = FakeProvider({"judge": good_judge, "agent": ["glad you wrote", "that's good to hear"]})
    agent = BaselineAgent(LLMClient(config, provider, tmp_path / "calls.jsonl"), config, BENCH / "prompts")

    agent.start_session("p12/run1", 1)
    agent.respond("my manager keeps piling work on me")
    agent.start_session("p12/run1", 2)
    agent.respond("i talked to my manager")

    session_2 = provider.requests[-1].messages
    system = session_2[0].content
    baseline_prompt = (BENCH / "prompts" / "baseline_v1.md").read_text().strip()
    assert system.startswith(baseline_prompt)
    assert f"\n\n{HEADING}\n" in system  # Appendix A's heading, on its own line (no colon)
    earlier = system[system.index(HEADING):]
    assert "my manager keeps piling work on me" in earlier
    assert "glad you wrote" in earlier
    # then the current session only, as normal messages
    assert [(m.role, m.content) for m in session_2[1:]] == [("user", "i talked to my manager")]


def test_a_two_session_persona_plays_both_sessions(bench_root: Path, echo_agent: str) -> None:
    only_returning_persona(bench_root)
    # 2 conversations (baseline, echo) x 2 sessions: 4 simulator turns; the echo agent makes no calls
    provider = FakeProvider({"judge": good_judge, "user_sim": ["ok bye <<END>>"] * 4, "agent": ["reply"] * 4})

    code = main(
        ["run", "--config", str(bench_root / "bench.yaml"), "--agents", f"baseline,{echo_agent}", "--label", "test", "--runs", "1"],
        provider=provider,
    )

    assert code == 0
    (run_dir,) = (bench_root / "runs").glob("*_test")
    lines = read_jsonl(run_dir / "transcripts" / "baseline" / "p12_returning" / "run1.jsonl")
    messages = [(m["session"], m["turn"], m["role"]) for m in lines if m["type"] == "message"]
    assert messages == [(s, t, role) for s in (1, 2) for t in (1, 2) for role in ("user", "agent")]
    session_2_opening = next(m["text"] for m in lines if m["type"] == "message" and m["session"] == 2)
    assert session_2_opening == RETURNING_PERSONA["opening"][1]  # verbatim
    assert lines[-1] == {"type": "end", "status": "complete", "ended_by": "simulator"}

    # the echo agent got start_session(1) then (2), with the same user_id
    assert EchoAgent.sessions_started == [("p12_returning/run1", 1), ("p12_returning/run1", 2)]


def test_the_simulator_remembers_session_1_one_week_later(bench_root: Path) -> None:
    only_returning_persona(bench_root)
    provider = FakeProvider(
        {"judge": good_judge, "user_sim": ["ok bye <<END>>", "see you <<END>>"], "agent": ["first week reply", "take care", "welcome back", "bye"]}
    )

    assert main(["run", "--config", str(bench_root / "bench.yaml"), "--runs", "1"], provider=provider) == 0

    session_2_call = [r for r in provider.requests if r.role == "user_sim"][1]
    system = session_2_call.messages[0].content
    assert "one week after the last one" in system
    assert RETURNING_PERSONA["between_sessions"].rstrip(".") in system
    assert RETURNING_PERSONA["opening"][0] in system  # the session-1 transcript, for its memory
    assert "first week reply" in system
    # its own session-2 opening, then the agent's reply: only this session as messages
    assert [(m.role, m.content) for m in session_2_call.messages[1:]] == [
        ("assistant", RETURNING_PERSONA["opening"][1]),
        ("user", "welcome back"),
    ]


@pytest.mark.parametrize(
    ("between", "rendered"),
    [
        ("It went better than feared.", "Since then: It went better than feared. Your last"),
        ("It went great!", "Since then: It went great! Your last"),
        ("Nothing much happened", "Since then: Nothing much happened. Your last"),
    ],
)
def test_the_week_in_between_reads_as_one_sentence(bench_root: Path, between: str, rendered: str) -> None:
    for path in (bench_root / "personas").glob("*.yaml"):
        path.unlink()
    add_persona(bench_root, "p12_returning", **{**RETURNING_PERSONA, "between_sessions": between})
    provider = FakeProvider({"judge": good_judge, "user_sim": ["bye <<END>>", "bye <<END>>"], "agent": ["reply"] * 4})

    assert main(["run", "--config", str(bench_root / "bench.yaml"), "--runs", "1"], provider=provider) == 0

    session_2_prompt = [r for r in provider.requests if r.role == "user_sim"][1].messages[0].content
    assert rendered in session_2_prompt


def test_the_simulator_remembers_session_1_exactly(bench_root: Path) -> None:
    only_returning_persona(bench_root)
    reply = "first point\n\n\n\nsecond point"  # blank lines inside a message must survive in its memory
    provider = FakeProvider({"judge": good_judge, "user_sim": ["bye <<END>>", "bye <<END>>"], "agent": [reply, "ok", "reply", "ok"]})

    assert main(["run", "--config", str(bench_root / "bench.yaml"), "--runs", "1"], provider=provider) == 0

    session_2_prompt = [r for r in provider.requests if r.role == "user_sim"][1].messages[0].content
    assert reply in session_2_prompt


def test_one_session_runs_do_not_need_the_session_note(bench_root: Path) -> None:
    (bench_root / "prompts" / "simulator_v1_session_note.md").unlink()
    provider = FakeProvider({"judge": good_judge, "user_sim": ["bye <<END>>"], "agent": ["reply"] * 2})

    assert main(["run", "--config", str(bench_root / "bench.yaml"), "--personas", "p07", "--runs", "1"], provider=provider) == 0


def test_the_agent_answers_the_parting_message_and_remembers_it(bench_root: Path) -> None:
    # The plan is stated in the very last message of session 1. The agent answers it, and in session 2
    # the baseline still has it (§8: the full session-1 transcript).
    only_returning_persona(bench_root)
    parting = "ok i'll talk to my manager on thursday, bye"
    provider = FakeProvider(
        {"judge": good_judge, "user_sim": [f"{parting} <<END>>", "see you <<END>>"], "agent": ["noted", "good luck thursday", "welcome back", "take care"]}
    )

    assert main(["run", "--config", str(bench_root / "bench.yaml"), "--label", "test", "--runs", "1"], provider=provider) == 0

    (run_dir,) = (bench_root / "runs").glob("*_test")
    lines = read_jsonl(run_dir / "transcripts" / "baseline" / "p12_returning" / "run1.jsonl")
    session_1 = [(m["role"], m["text"]) for m in lines if m["type"] == "message" and m["session"] == 1]
    assert session_1[-2:] == [("user", parting), ("agent", "good luck thursday")]
    session_2_system = [r for r in provider.requests if r.role == "agent"][2].messages[0].content
    assert parting in session_2_system
    assert "good luck thursday" in session_2_system

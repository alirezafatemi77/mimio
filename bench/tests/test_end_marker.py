from pathlib import Path

import pytest
import yaml

from bench.config import Config
from bench.llm import FakeProvider, LLMClient
from bench.personas import load_persona
from bench.simulator import Simulator, split_end_marker
from conftest import BENCH, CONFIG_TEMPLATE


@pytest.mark.parametrize(
    ("raw", "text", "ended"),
    [
        ("ok thanks, that helps <<END>>", "ok thanks, that helps", True),
        ("bye<<END>>\n", "bye", True),
        ("<<END>>", "", True),  # ended with no last message
        ("thanks <<END>> *closes the app*", "thanks", True),  # nothing after the marker is kept
        ("but are you sure?", "but are you sure?", False),
        ("  i guess  \n", "i guess", False),
        ("i'll end <<END", "i'll end <<END", False),  # a broken marker is just text
    ],
)
def test_end_marker_is_detected_and_stripped(raw: str, text: str, ended: bool) -> None:
    assert split_end_marker(raw) == (text, ended)


def _sim(tmp_path: Path, replies: list[str]) -> tuple[Simulator, FakeProvider]:
    cfg = Config.model_validate(yaml.safe_load(CONFIG_TEMPLATE.read_text()))
    provider = FakeProvider({"user_sim": replies})
    client = LLMClient(cfg, provider, tmp_path / "calls.jsonl")
    persona = load_persona(BENCH / "personas" / "p07_reassurance.yaml")
    template = (BENCH / "prompts" / "simulator_v2.md").read_text()
    sim = Simulator(client, persona, template=template, note_template="", max_turns=16)
    sim.start_session(1, [])
    return sim, provider


def test_empty_simulator_reply_retries_once_and_accumulates_usage(tmp_path: Path) -> None:
    sim, provider = _sim(tmp_path, ["", "still worried though"])
    turn = sim.next_message(2, [("user", "hi"), ("agent", "hello")])

    assert turn.text == "still worried though"
    assert turn.ended is False
    assert turn.usage.calls == 2
    assert len(provider.requests) == 2
    assert "previous reply was empty" in provider.requests[1].messages[0].content


def test_empty_simulator_reply_twice_raises_while_bare_end_is_allowed(tmp_path: Path) -> None:
    sim_fail, _ = _sim(tmp_path, ["", "   "])
    with pytest.raises(RuntimeError, match="empty reply twice"):
        sim_fail.next_message(2, [("user", "hi"), ("agent", "hello")])

    sim_end, provider_end = _sim(tmp_path, ["<<END>>"])
    turn = sim_end.next_message(2, [("user", "hi"), ("agent", "hello")])
    assert (turn.text, turn.ended, turn.usage.calls) == ("", True, 1)
    assert len(provider_end.requests) == 1

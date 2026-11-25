"""The shared LLM client: cost per call and the spending cap (bench spec §4, §13)."""

import json
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml

from bench.config import Config
from bench.llm import BudgetExhausted, FakeProvider, LLMClient, Message

from conftest import CONFIG_TEMPLATE

# Fake tokens are word counts: this prompt is 3 tokens in, each reply "a b" is 2 tokens out.
PROMPT = [Message(role="user", content="one two three")]


def config(max_cost_usd: float | None = None, agent_price: tuple[float, float] = (2.0, 10.0)) -> Config:
    data: dict[str, Any] = yaml.safe_load(CONFIG_TEMPLATE.read_text())
    data["run"]["max_cost_usd"] = max_cost_usd
    data["prices_usd_per_mtok"]["<agent-model-id>"] = {"in": agent_price[0], "out": agent_price[1]}
    return Config.model_validate(data)


def test_each_call_costs_its_tokens_at_the_configured_prices(tmp_path: Path) -> None:
    log = tmp_path / "calls.jsonl"
    client = LLMClient(config(), FakeProvider({"agent": ["a b"]}), log)

    client.complete("agent", PROMPT)

    # 3 tokens in at $2/M + 2 tokens out at $10/M = $0.000026
    (call,) = [json.loads(line) for line in log.read_text().splitlines()]
    assert call["cost_usd"] == pytest.approx(0.000026)
    assert client.spent_usd == pytest.approx(0.000026)


def test_no_call_starts_once_spend_reaches_the_cap(tmp_path: Path) -> None:
    # Each call costs $0.000026. Cap $0.00005: calls 1 and 2 start (spent 0, then 0.000026),
    # call 3 is refused (spent 0.000052 >= cap). Overshoot is the one call that was admitted.
    provider = FakeProvider({"agent": ["a b"] * 5})
    client = LLMClient(config(max_cost_usd=0.00005), provider, tmp_path / "calls.jsonl")

    client.complete("agent", PROMPT)
    client.complete("agent", PROMPT)
    with pytest.raises(BudgetExhausted):
        client.complete("agent", PROMPT)

    assert len(provider.requests) == 2  # the refused call never reached the provider
    assert client.spent_usd == pytest.approx(0.000052)


def test_concurrent_calls_overshoot_the_cap_by_at_most_the_calls_in_flight(tmp_path: Path) -> None:
    threads, cost = 8, 0.000026
    cap = 10 * cost
    provider = FakeProvider({"agent": ["a b"] * 200}, delay_s=0.005)
    log = tmp_path / "calls.jsonl"
    client = LLMClient(config(max_cost_usd=cap), provider, log)

    def keep_calling() -> None:
        try:
            while True:
                client.complete("agent", PROMPT)
        except BudgetExhausted:
            pass

    workers = [threading.Thread(target=keep_calling) for _ in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()

    assert cap <= client.spent_usd <= cap + threads * cost
    lines = [json.loads(line) for line in log.read_text().splitlines()]  # every line intact
    assert len(lines) == len(provider.requests)
    assert sum(c["cost_usd"] for c in lines) == pytest.approx(client.spent_usd)


def test_a_failed_call_is_logged_with_its_error(tmp_path: Path) -> None:
    log = tmp_path / "calls.jsonl"
    client = LLMClient(config(), FakeProvider({"agent": []}), log)  # no reply left: the call fails

    with pytest.raises(RuntimeError):
        client.complete("agent", PROMPT)

    (call,) = [json.loads(line) for line in log.read_text().splitlines()]
    assert call["role"] == "agent"
    assert "no scripted reply" in call["error"]
    assert client.spent_usd == 0


def test_a_max_tokens_override_stays_within_the_role_limit(tmp_path: Path) -> None:
    provider = FakeProvider({"agent": ["a b", "a b"]})
    client = LLMClient(config(), provider, tmp_path / "calls.jsonl")

    client.complete("agent", PROMPT, max_tokens=8)
    client.complete("agent", PROMPT, max_tokens=100_000)  # above the agent's 600

    assert [r.max_tokens for r in provider.requests] == [8, 600]
    with pytest.raises(ValueError):
        client.complete("agent", PROMPT, max_tokens=0)


def test_a_failed_call_is_counted_once_without_tokens_or_spend(tmp_path: Path) -> None:
    # One call succeeds, the next fails (no reply left): 2 lines in calls.jsonl, so 2 calls in cost.json,
    # but only the successful call's tokens and spend (a failure returns no usage).
    log, cost_file = tmp_path / "calls.jsonl", tmp_path / "cost.json"
    client = LLMClient(config(), FakeProvider({"agent": ["a b"]}), log, cost_file)

    client.complete("agent", PROMPT)
    with pytest.raises(RuntimeError):
        client.complete("agent", PROMPT)

    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(lines) == 2
    agent = json.loads(cost_file.read_text())["by_role"]["agent"]
    assert agent == {"calls": 2, "tokens_in": 3, "tokens_out": 2, "cost_usd": pytest.approx(0.000026)}


def test_reasoning_effort_is_forwarded_to_provider_request(tmp_path: Path) -> None:
    data: dict[str, Any] = yaml.safe_load(CONFIG_TEMPLATE.read_text())
    data["reasoning_effort"] = {"agent": None, "user_sim": "low", "judge": "minimal"}
    cfg = Config.model_validate(data)
    provider = FakeProvider({"user_sim": ["hi"], "judge": ["ok"], "validation_judge": ["ok"]})
    client = LLMClient(cfg, provider, tmp_path / "calls.jsonl")

    client.complete("user_sim", PROMPT)
    client.complete("judge", PROMPT)
    client.complete("validation_judge", PROMPT)

    assert [r.reasoning_effort for r in provider.requests] == ["low", "minimal", "minimal"]

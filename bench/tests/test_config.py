from pathlib import Path

import pytest
import yaml

from typing import Any

from bench.config import ConfigError, load_config

from conftest import BENCH, CONFIG_TEMPLATE

BENCH_YAML = CONFIG_TEMPLATE


def test_the_config_template_loads_with_open_items_left_open() -> None:
    config = load_config(BENCH_YAML)

    assert config.models.agent_model == "<agent-model-id>"
    assert config.temperature.agent == 0.7
    assert config.max_tokens.user_sim == 300
    assert config.run.runs_per_persona == 3
    assert config.run.max_cost_usd is None
    assert config.reasoning_effort_for("user_sim") is None
    assert config.prices_usd_per_mtok["<judge-model-id>"].in_ == 0.0


def test_reasoning_effort_defaults_when_omitted_and_validates_values(tmp_path: Path) -> None:
    data = yaml.safe_load(BENCH_YAML.read_text())
    data.pop("reasoning_effort", None)
    path = tmp_path / "bench_old.yaml"
    path.write_text(yaml.safe_dump(data))
    old_cfg = load_config(path)
    assert old_cfg.reasoning_effort_for("agent") is None
    assert old_cfg.reasoning_effort_for("user_sim") is None
    assert old_cfg.reasoning_effort_for("validation_judge") is None

    data["reasoning_effort"] = {"agent": None, "user_sim": "low", "judge": "minimal"}
    path.write_text(yaml.safe_dump(data))
    new_cfg = load_config(path)
    assert new_cfg.reasoning_effort_for("user_sim") == "low"
    assert new_cfg.reasoning_effort_for("validation_judge") == "minimal"

    data["reasoning_effort"] = {"agent": "invalid_level", "user_sim": None, "judge": None}
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError) as err:
        load_config(path)
    assert "reasoning_effort.agent" in str(err.value)


def test_unknown_key_is_rejected_naming_file_and_field(tmp_path: Path) -> None:
    data = yaml.safe_load(BENCH_YAML.read_text())
    data["run"]["max_turn"] = data["run"].pop("max_turns")
    path = tmp_path / "bench.yaml"
    path.write_text(yaml.safe_dump(data))

    with pytest.raises(ConfigError) as err:
        load_config(path)

    assert "bench.yaml" in str(err.value)
    assert "run.max_turn" in str(err.value)


@pytest.mark.parametrize("cap", [float("inf"), float("nan"), 0, -1])
def test_a_spending_cap_must_be_a_real_positive_amount(tmp_path: Path, cap: float) -> None:
    # An infinite cap would count as "set" but mean no cap at all.
    data = yaml.safe_load(BENCH_YAML.read_text())
    data["run"]["max_cost_usd"] = cap
    path = tmp_path / "bench.yaml"
    path.write_text(yaml.safe_dump(data))

    with pytest.raises(ConfigError) as err:
        load_config(path)

    assert "run.max_cost_usd" in str(err.value)


def _shape(data: Any, path: str = "") -> set[str]:
    """Every key path in a config, except the model IDs used as price-table keys (the operator renames them)."""
    if not isinstance(data, dict):
        return set()
    keys = set()
    for key, value in data.items():
        if path == "prices_usd_per_mtok":
            continue
        here = f"{path}.{key}" if path else str(key)
        keys |= {here} | _shape(value, here)
    return keys


def test_the_template_is_the_committed_example() -> None:
    assert CONFIG_TEMPLATE == BENCH / "bench.example.yaml"
    assert _shape(yaml.safe_load(CONFIG_TEMPLATE.read_text()))


def test_the_operators_bench_yaml_has_the_templates_shape() -> None:
    """The tests use the committed template, so the operator's bench.yaml (git-ignored: real model IDs, prices
    and cap) never changes a test. When it exists, the two must have the same keys, or tests would check a
    config nobody uses. A fresh checkout has none."""
    operator_file = BENCH / "bench.yaml"
    if not operator_file.is_file():
        pytest.skip("no operator bench.yaml (copy bench.example.yaml to make one)")
    operator = yaml.safe_load(operator_file.read_text())
    template = yaml.safe_load(CONFIG_TEMPLATE.read_text())

    assert _shape(operator) == _shape(template)

from pathlib import Path

import pytest
import yaml

from bench.config import ConfigError, load_config

BENCH_YAML = Path(__file__).parents[1] / "bench.yaml"


def test_committed_config_loads_with_open_items_left_open() -> None:
    config = load_config(BENCH_YAML)

    assert config.models.agent_model == "<agent-model-id>"
    assert config.temperature.agent == 0.7
    assert config.max_tokens.user_sim == 300
    assert config.run.runs_per_persona == 3
    assert config.run.max_cost_usd is None
    assert config.prices_usd_per_mtok["<judge-model-id>"].in_ == 0.0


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

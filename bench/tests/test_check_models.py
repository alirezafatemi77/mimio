"""`bench check-models` through the CLI, with the fake provider (bench spec §15)."""

from pathlib import Path

import pytest
import yaml

from bench.cli import main
from bench.config import Role
from bench.llm import FakeProvider

MODELS = ["<agent-model-id>", "<user-sim-model-id>", "<judge-model-id>", "<validation-judge-model-id>"]


def fake(offered: list[str]) -> FakeProvider:
    roles: list[Role] = ["agent", "user_sim", "judge", "validation_judge"]
    return FakeProvider({role: ["OK"] for role in roles}, models=offered)


def check(root: Path, provider: FakeProvider) -> int:
    return main(["check-models", "--config", str(root / "bench.yaml")], provider=provider)


def report_line(out: str, model: str) -> str:
    (line,) = [line for line in out.splitlines() if model in line]
    return line


def test_all_four_models_pass(bench_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    provider = fake(MODELS)

    assert check(bench_root, provider) == 0

    out = capsys.readouterr().out
    for model in MODELS:
        assert "pass" in report_line(out, model)
    assert len(provider.requests) == 4  # one tiny call each
    assert all(r.max_tokens <= 16 for r in provider.requests)


def test_a_model_the_provider_does_not_offer_fails(bench_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    provider = fake([m for m in MODELS if m != "<judge-model-id>"])

    assert check(bench_root, provider) != 0

    line = report_line(capsys.readouterr().out, "<judge-model-id>")
    assert "FAIL" in line
    assert "not offered" in line
    assert all(r.model != "<judge-model-id>" for r in provider.requests)  # no call for it


def test_a_model_without_a_price_fails(bench_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = yaml.safe_load((bench_root / "bench.yaml").read_text())
    del config["prices_usd_per_mtok"]["<validation-judge-model-id>"]
    (bench_root / "bench.yaml").write_text(yaml.safe_dump(config))
    provider = fake(MODELS)

    assert check(bench_root, provider) != 0

    line = report_line(capsys.readouterr().out, "<validation-judge-model-id>")
    assert "FAIL" in line
    assert "no price" in line
    assert all(r.model != "<validation-judge-model-id>" for r in provider.requests)

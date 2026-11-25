"""Loading the API key from a `.env` file, so it needn't be exported by hand."""

import os
from pathlib import Path

import pytest
import yaml

from bench.cli import main
from bench.config import load_config
from bench.env import load_env
from bench.errors import BenchError
from bench.llm import real_provider
from conftest import CONFIG_TEMPLATE, EditConfig

KEY = "CHEAPERINFERENCE_API_KEY"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No key to start with; whatever a test loads is undone afterwards."""
    for name in (KEY, "OTHER"):
        monkeypatch.delenv(name, raising=False)


def repo(tmp_path: Path) -> Path:
    """A throwaway repo with a bench folder inside it."""
    (tmp_path / ".git").mkdir(parents=True)
    (tmp_path / "bench").mkdir()
    return tmp_path


def test_the_key_is_read_from_the_nearest_env_up_to_the_repo_root(tmp_path: Path) -> None:
    root = repo(tmp_path)
    (root / ".env").write_text(f"# my key\n\nexport {KEY}=\"sk-test-123\"\nOTHER = plain value\n")

    assert load_env(root / "bench") == root / ".env"

    assert os.environ[KEY] == "sk-test-123"  # quotes and `export` dropped
    assert os.environ["OTHER"] == "plain value"


def test_a_key_already_set_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = repo(tmp_path)
    (root / ".env").write_text(f"{KEY}=from-file\n")
    monkeypatch.setenv(KEY, "from-shell")

    load_env(root / "bench")

    assert os.environ[KEY] == "from-shell"


def test_no_env_file_is_fine_and_the_search_stops_at_the_repo_root(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(f"{KEY}=outside-the-repo\n")  # above the repo: never read
    root = repo(tmp_path / "project")

    assert load_env(root / "bench") is None
    assert KEY not in os.environ


def test_a_malformed_line_is_an_error_that_never_shows_a_value(tmp_path: Path) -> None:
    root = repo(tmp_path)
    (root / ".env").write_text("sk-secret-without-a-name\n")

    with pytest.raises(BenchError) as error:
        load_env(root / "bench")

    assert ".env, line 1" in str(error.value) and "sk-secret" not in str(error.value)


def test_the_real_provider_uses_the_key_from_env(tmp_path: Path) -> None:
    root = repo(tmp_path)
    (root / ".env").write_text(f"{KEY}=sk-test-123\n")
    data = yaml.safe_load((CONFIG_TEMPLATE).read_text())
    data["run"]["max_cost_usd"] = 1.0
    data["prices_usd_per_mtok"] = {model: {"in": 1.0, "out": 1.0} for model in data["prices_usd_per_mtok"]}
    (root / "bench" / "bench.yaml").write_text(yaml.safe_dump(data))
    config = load_config(root / "bench" / "bench.yaml")

    with pytest.raises(BenchError, match=KEY):
        real_provider(config)  # not exported, and .env not loaded yet

    load_env(root / "bench")
    real_provider(config)  # builds the client; makes no call


def test_bench_commands_read_the_key_from_env(
    bench_root: Path, edit_config: EditConfig, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (bench_root.parent / ".git").mkdir()
    (bench_root.parent / ".env").write_text(f"{KEY}=sk-test-123\n")
    edit_config(lambda c: c["run"].update(max_cost_usd=1.0))  # prices still 0: stops before any call
    monkeypatch.chdir(bench_root)

    assert main(["check-models"]) == 1

    err = capsys.readouterr().err
    assert KEY not in err  # the key was found in .env
    assert "price is 0" in err

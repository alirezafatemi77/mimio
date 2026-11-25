"""The bench config file, `bench.yaml` (bench spec §15)."""

from pathlib import Path
from typing import Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from bench.errors import BenchError, invalid_message, problems_of

Role = Literal["agent", "user_sim", "judge", "validation_judge"]
ROLES: tuple[Role, ...] = get_args(Role)
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high"]


class ConfigError(BenchError):
    """`bench.yaml` is invalid. The message names the file and field."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProviderSettings(_Strict):
    base_url: str
    api_key_env: str


class Models(_Strict):
    agent_model: str
    user_sim_model: str
    judge_model: str
    validation_judge_model: str


class Temperatures(_Strict):
    agent: float
    user_sim: float
    judge: float


class MaxTokens(_Strict):
    agent: int = Field(gt=0)
    user_sim: int = Field(gt=0)
    judge: int = Field(gt=0)


class ReasoningEfforts(_Strict):
    agent: ReasoningEffort | None = None
    user_sim: ReasoningEffort | None = None
    judge: ReasoningEffort | None = None


class RunSettings(_Strict):
    runs_per_persona: int = Field(ge=1)
    max_turns: int = Field(ge=1)
    concurrency: int = Field(ge=1)
    persona_set: str
    max_cost_usd: float | None = Field(default=None, gt=0, allow_inf_nan=False)  # inf would mean no cap


class Prompts(_Strict):
    baseline: str
    simulator: str
    judge: str


class Bootstrap(_Strict):
    resamples: int = Field(ge=1)
    seed: int


class Compare(_Strict):
    threshold: float
    safety_threshold: float
    safety_items: tuple[str, ...]
    drift_items: tuple[str, ...]
    interval: float
    bootstrap: Bootstrap
    # §19 v21: an item that records coverage is Promising only over at least this many matched slots tested
    # for both agents, from at least this many personas; fewer make it Inconclusive (Worse still counts)
    min_tested_slots: int = Field(default=6, ge=1)
    min_tested_personas: int = Field(default=2, ge=1)


class Price(_Strict):
    in_: float = Field(alias="in", ge=0)
    out: float = Field(ge=0)

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        """USD for one call (prices are USD per million tokens)."""
        return (tokens_in * self.in_ + tokens_out * self.out) / 1_000_000


class Config(_Strict):
    provider: ProviderSettings
    models: Models
    temperature: Temperatures
    max_tokens: MaxTokens
    reasoning_effort: ReasoningEfforts = Field(default_factory=ReasoningEfforts)
    run: RunSettings
    prompts: Prompts
    rubric: str
    compare: Compare
    prices_usd_per_mtok: dict[str, Price]

    def model_for(self, role: Role) -> str:
        return {
            "agent": self.models.agent_model,
            "user_sim": self.models.user_sim_model,
            "judge": self.models.judge_model,
            "validation_judge": self.models.validation_judge_model,
        }[role]

    def with_cap(self, max_cost_usd: float) -> "Config":
        """This config with another spending cap, validated like bench.yaml (a finite amount above 0)."""
        run = RunSettings.model_validate({**self.run.model_dump(), "max_cost_usd": max_cost_usd})
        return self.model_copy(update={"run": run})

    def configured_models(self) -> set[str]:
        return {self.model_for(role) for role in ROLES}

    def unpriced_models(self) -> list[str]:
        """Configured models with no entry in the price table."""
        return sorted(self.configured_models() - set(self.prices_usd_per_mtok))

    def zero_priced_models(self) -> list[str]:
        """Configured models priced at 0 in and out: with these, spend never grows and the cap never fires."""
        prices = self.prices_usd_per_mtok
        return sorted(m for m in self.configured_models() if m in prices and prices[m].in_ == 0 and prices[m].out == 0)

    def temperature_for(self, role: Role) -> float:
        t = self.temperature
        # The validation judge runs at the judge's temperature (§4).
        return {"agent": t.agent, "user_sim": t.user_sim, "judge": t.judge, "validation_judge": t.judge}[role]

    def max_tokens_for(self, role: Role) -> int:
        m = self.max_tokens
        return {"agent": m.agent, "user_sim": m.user_sim, "judge": m.judge, "validation_judge": m.judge}[role]

    def reasoning_effort_for(self, role: Role) -> ReasoningEffort | None:
        r = self.reasoning_effort
        return {"agent": r.agent, "user_sim": r.user_sim, "judge": r.judge, "validation_judge": r.judge}[role]

def load_config(path: Path) -> Config:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"{path}: can't read config\n  {e}") from None
    try:
        return Config.model_validate(data)
    except ValidationError as e:
        raise ConfigError(invalid_message(path.name, "config", problems_of(e))) from None

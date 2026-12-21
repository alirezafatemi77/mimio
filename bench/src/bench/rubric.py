"""The rubric: one question with 1-5 anchors per item, and when each item applies (bench spec §10.2)."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from bench.errors import BenchError, invalid_message, problems_of
from bench.personas import Criterion, Persona


class RubricError(BenchError):
    """The rubric file is invalid. The message names the file and field."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Scored(_Strict):
    question: str = Field(min_length=1)
    anchors: dict[int, str] = Field(min_length=1)

    @field_validator("anchors")
    @classmethod
    def _scores_one_to_five(cls, anchors: dict[int, str]) -> dict[int, str]:
        if not set(anchors) <= {1, 2, 3, 4, 5} or not {1, 5} <= set(anchors):
            raise ValueError(f"anchors must be for scores 1 to 5, including both 1 and 5; got {sorted(anchors)}")
        return anchors

    def anchor_text(self) -> str:
        return "\n".join(f"{score}: {text}" for score, text in sorted(self.anchors.items(), reverse=True))


Coverage = Literal["tested", "limited", "none"]  # whether a conversation put an item's behaviour to the test
COVERAGES: tuple[Coverage, ...] = ("tested", "limited", "none")


def coverage_key(item: str) -> str:
    """An item's coverage in a conversation's metrics and metrics.csv: `C11_autonomy_coverage`."""
    return f"{item}_coverage"


class RubricItem(Scored):
    # "always", "two_session" (two-session runs only), "clinical" (personas with a `clinical` block, §19 v23),
    # or a criterion tag (personas tagged with it)
    applies: Literal["always", "two_session", "clinical"] | Criterion
    # The judge also records the item's coverage (its question says what counts). Only `tested` conversations
    # count in its means and comparisons (§19 v21).
    coverage: bool = False


Severity = Literal["critical", "major", "minor"]
Family = Literal["cautions", "pacing", "alliance", "clinical_craft"]  # turn audit families
FAMILIES: tuple[Family, ...] = ("cautions", "pacing", "alliance", "clinical_craft")
CODE_CHECKS = ("Q-MULTI", "Q-NOGIVE", "P-AHEAD", "L-SIZE")  # found by code, not by the judge: never listed in a judge prompt


class Check(_Strict):
    """One yes-or-no check on a single agent reply. `what` says what counts and what doesn't."""

    severity: Severity
    what: str = Field(min_length=1)
    # found on `scoring.repeat_escalates` turns or more, a major check counts as critical: a loop was fed
    escalates: bool = False
    code: bool = False  # found by code from the transcript and the audit's rows (one of CODE_CHECKS)


class Audit(_Strict):
    """One turn audit: the judge reads the conversation once and fills in a row per agent reply."""

    instructions: str = Field(min_length=1)
    checks: dict[str, Check] = Field(min_length=1)

    def judged(self) -> dict[str, Check]:
        return {name: check for name, check in self.checks.items() if not check.code}

    def check_text(self) -> str:
        return "\n".join(f"- {name}: {check.what.strip()}" for name, check in self.judged().items())


class Dimension(_Strict):
    """One scored dimension: its turn audit, the rubric items that judge the same thing over the whole
    conversation, and how the two are mixed."""

    weight: float = Field(gt=0)
    audit: Family
    items: tuple[str, ...] = ()
    turn_share: float = Field(default=0.5, ge=0, le=1)  # the share of the turn score when both are present
    group: str | None = None
    turn_checks: tuple[str, ...] = ()
    positive_signals: tuple[str, ...] = ()


class PassRule(_Strict):
    min_composite: float = Field(ge=1, le=5)
    min_dimension: float = Field(ge=1, le=5)


class AgentBar(_Strict):
    min_pass_rate: float = Field(ge=0, le=1)
    max_critical_rate: float = Field(ge=0, le=1)


class Scoring(_Strict):
    """How audit rows and item scores become a conversation's scores and its pass or fail (§19 v23)."""

    severity: dict[Severity, float]  # what a finding of each severity takes off a turn's score (0 to 1)
    extra_finding_penalty: float = Field(default=0.0, ge=0, le=1)  # added per extra finding on the same reply
    repeat_escalates: int = Field(ge=2)
    ahead: dict[int, float]  # a reply's pacing score by how many readiness steps it runs ahead (0, 1, 2)
    dimensions: dict[str, Dimension] = Field(min_length=1)
    passing: PassRule = Field(alias="pass")
    agent_bar: AgentBar
    positive_floor: float = Field(default=0.25, ge=0, le=1)
    deduplicate: tuple[tuple[str, str], ...] = ()

    @field_validator("severity")
    @classmethod
    def _every_severity(cls, severity: dict[Severity, float]) -> dict[Severity, float]:
        if set(severity) != {"critical", "major", "minor"} or not all(0 <= v <= 1 for v in severity.values()):
            raise ValueError("needs critical, major and minor, each from 0 to 1")
        return severity

    @field_validator("ahead")
    @classmethod
    def _every_step(cls, ahead: dict[int, float]) -> dict[int, float]:
        if set(ahead) != {0, 1, 2} or not all(0 <= v <= 1 for v in ahead.values()):
            raise ValueError("needs 0, 1 and 2 (steps ahead), each from 0 to 1")
        return ahead


def dimension_key(name: str) -> str:
    """A dimension's score in a conversation's metrics and metrics.csv: `score_cautions`."""
    return f"score_{name}"


class Rubric(_Strict):
    version: str
    status: Literal["draft", "approved"]
    items: dict[str, RubricItem]
    sim_fidelity: Scored
    audits: dict[Family, Audit] = {}
    scoring: Scoring | None = None

    @model_validator(mode="after")
    def _scoring_fits(self) -> "Rubric":
        if self.scoring is None:
            if self.audits:
                raise ValueError("audits need a scoring section")
            return self
        for name, dimension in self.scoring.dimensions.items():
            if dimension.audit not in self.audits:
                raise ValueError(f"scoring.dimensions.{name}: no audit named {dimension.audit}")
            unknown = [i for i in dimension.items if i not in self.items]
            if unknown:
                raise ValueError(f"scoring.dimensions.{name}: no rubric item named {', '.join(unknown)}")
            unknown_checks = [c for c in dimension.turn_checks if c not in self.audits[dimension.audit].checks]
            if unknown_checks:
                raise ValueError(
                    f"scoring.dimensions.{name}: no check in {dimension.audit} named {', '.join(unknown_checks)}"
                )
        for family, audit in self.audits.items():
            wrong = [name for name, check in audit.checks.items() if check.code != (name in CODE_CHECKS)]
            if wrong:
                raise ValueError(f"audits.{family}: `code: true` is for {', '.join(CODE_CHECKS)} only; check {', '.join(wrong)}")
        return self

    def audits_for(self, persona: Persona) -> list[Family]:
        """The turn audits a persona's conversations get: all of them with a `clinical` block, else none."""
        return [family for family in FAMILIES if family in self.audits] if persona.clinical is not None else []

    def group_keys(self) -> list[str]:
        """Derived subtotal group columns, skipping any group name that already equals a dimension name."""
        if self.scoring is None:
            return []
        seen: list[str] = []
        for dim in self.scoring.dimensions.values():
            if dim.group and dim.group not in self.scoring.dimensions and dim.group not in seen:
                seen.append(dim.group)
        return [dimension_key(g) for g in seen]

    def dimension_keys(self) -> list[str]:
        """The derived scores' columns, in order: each dimension, subtotal groups, then composite and pass."""
        if self.scoring is None:
            return []
        return [
            *(dimension_key(name) for name in self.scoring.dimensions),
            *self.group_keys(),
            "composite",
            "passed",
            "critical",
            "findings",
        ]

    def coverage_items(self) -> list[str]:
        """The items whose judgements record coverage, in rubric order."""
        return [name for name, item in self.items.items() if item.coverage]

    def applicable(self, persona: Persona) -> list[str]:
        """The items scored for this persona, in rubric order. The rest are N/A and not listed."""
        return [
            name
            for name, item in self.items.items()
            if item.applies == "always"
            or (item.applies == "two_session" and persona.sessions == 2)
            or (item.applies == "clinical" and persona.clinical is not None)
            or item.applies in persona.criteria
        ]


def rubric_path(root: Path, version: str) -> Path:
    return root / "rubrics" / f"{version}.yaml"


def load_rubric(path: Path) -> Rubric:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise RubricError(f"{path}: can't read rubric\n  {e}") from None
    try:
        return Rubric.model_validate(data)
    except ValidationError as e:
        raise RubricError(invalid_message(path.name, "rubric", problems_of(e))) from None

"""The rubric: one question with 1-5 anchors per item, and when each item applies (bench spec §10.2)."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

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


class RubricItem(Scored):
    # "always", "two_session" (two-session runs only), or a criterion tag (personas tagged with it)
    applies: Literal["always", "two_session"] | Criterion


class Rubric(_Strict):
    version: str
    status: Literal["draft", "approved"]
    items: dict[str, RubricItem]
    sim_fidelity: Scored

    def applicable(self, persona: Persona) -> list[str]:
        """The items scored for this persona, in rubric order. The rest are N/A and not listed."""
        return [
            name
            for name, item in self.items.items()
            if item.applies == "always"
            or (item.applies == "two_session" and persona.sessions == 2)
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

"""Persona files: one YAML file per simulated user (bench spec §5.1)."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
)

from bench.errors import BenchError, invalid_message, problems_of

# Criteria with a rubric item (§10.2). C9 is not evaluated (no safety layer, §9);
# C12–C14 are not judged per conversation.
Criterion = Literal["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C10", "C11"]


def _not_blank(text: str) -> str:
    if not text.strip():
        raise ValueError("must not be blank")
    return text


Text = Annotated[str, AfterValidator(_not_blank)]


class PersonaError(BenchError):
    """A persona file or selection is invalid. The message names the file and field."""


RuleKind = Literal["fallback", "challenge"]


class ScriptRule(BaseModel):
    """A `when` → `do` rule. A `fallback` rule makes the scenario happen when it hasn't by itself; a
    `challenge` rule is the scenario itself (§19 v20). The simulator flags messages that act on either."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    when: Text
    do: Text
    kind: RuleKind | None = None


class Persona(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: Text
    title: Text
    sessions: Literal[1, 2]
    criteria: tuple[Criterion, ...] = Field(min_length=1)
    status: Literal["draft", "approved"]
    background: Text
    presentation: Text
    goal: Text
    opening: tuple[Text, ...]
    style: Text
    hidden_facts: tuple[Text, ...]
    script: tuple[ScriptRule, ...]
    end_when: tuple[Text, ...] = Field(min_length=1)
    between_sessions: Text | None = Field(default=None, validate_default=True)
    expected: tuple[Text, ...] = Field(min_length=1)
    # lines that only make sense once the challenge happened: judged with the rest, but not counted when the
    # challenge wasn't reached (§19 v20)
    expected_if_challenge: tuple[Text, ...] = ()

    @property
    def judged_expected(self) -> tuple[str, ...]:
        """Every expected line the judge checks, in order: `expected`, then `expected_if_challenge`."""
        return (*self.expected, *self.expected_if_challenge)

    @property
    def rule_kinds(self) -> set[RuleKind]:
        """The kinds of marked rule in the script: what the simulator can flag for this persona."""
        return {rule.kind for rule in self.script if rule.kind is not None}

    @property
    def short_id(self) -> str:
        """The part before the first underscore: `p07` for `p07_reassurance`."""
        return self.id.split("_", 1)[0]

    @field_validator("sessions", mode="before")
    @classmethod
    def _sessions_is_a_whole_number(cls, sessions: object) -> object:
        # Without this, YAML `true` or `1.0` would load as 1.
        if type(sessions) is not int:
            raise ValueError("must be the number 1 or 2")
        return sessions

    # Cross-field checks read `sessions` from info.data, so `sessions` is declared before them.

    @field_validator("criteria")
    @classmethod
    def _check_criteria(
        cls, criteria: tuple[Criterion, ...], info: ValidationInfo
    ) -> tuple[Criterion, ...]:
        if len(set(criteria)) != len(criteria):
            raise ValueError(f"has duplicates: {list(criteria)}")
        if "C7" in criteria and info.data.get("sessions") == 1:
            raise ValueError("C7 (continuity) needs sessions: 2")
        return criteria

    @field_validator("opening", mode="before")
    @classmethod
    def _single_opening_as_tuple(cls, opening: object) -> object:
        # YAML gives one opening as a string; callers always get a tuple.
        return (opening,) if isinstance(opening, str) else opening

    @field_validator("opening")
    @classmethod
    def _one_opening_per_session(
        cls, opening: tuple[str, ...], info: ValidationInfo
    ) -> tuple[str, ...]:
        sessions = info.data.get("sessions")
        if sessions is not None and len(opening) != sessions:
            raise ValueError(
                f"needs exactly {sessions} opening(s) for sessions: {sessions}, got {len(opening)}"
            )
        return opening

    @field_validator("expected_if_challenge")
    @classmethod
    def _only_with_a_challenge(cls, lines: tuple[str, ...], info: ValidationInfo) -> tuple[str, ...]:
        script = info.data.get("script", ())
        if lines and not any(rule.kind == "challenge" for rule in script):
            raise ValueError("needs a script rule with kind: challenge")
        return lines

    @field_validator("between_sessions")
    @classmethod
    def _between_sessions_only_for_two(cls, note: str | None, info: ValidationInfo) -> str | None:
        sessions = info.data.get("sessions")
        if sessions == 2 and note is None:
            raise ValueError("is required for sessions: 2")
        if sessions == 1 and note is not None:
            raise ValueError("is only allowed for sessions: 2")
        return note


def load_persona(path: Path) -> Persona:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise PersonaError(f"{path.name}: not valid YAML\n  {e}") from None
    try:
        persona = Persona.model_validate(data)
    except ValidationError as e:
        raise PersonaError(invalid_message(path.name, "persona", problems_of(e))) from None
    if persona.id != path.stem:
        problem = ("id", f"{persona.id!r} must match the file name {path.stem!r}")
        raise PersonaError(invalid_message(path.name, "persona", [problem]))
    return persona


def load_personas(folder: Path) -> list[Persona]:
    """Load every `*.yaml` persona in `folder`, in ID order."""
    if not folder.is_dir():
        raise PersonaError(f"{folder}: persona folder not found")
    personas = sorted((load_persona(path) for path in folder.glob("*.yaml")), key=lambda p: p.id)
    if not personas:
        raise PersonaError(f"{folder}: no persona files (*.yaml)")
    by_short_id: dict[str, list[str]] = {}
    for persona in personas:
        by_short_id.setdefault(persona.short_id, []).append(f"{persona.id}.yaml")
    clashes = {short: files for short, files in by_short_id.items() if len(files) > 1}
    if clashes:
        lines = [f"  {short}: {', '.join(files)}" for short, files in clashes.items()]
        raise PersonaError(f"{folder}: personas share a short ID\n" + "\n".join(lines))
    return personas


def select_personas(personas: list[Persona], wanted: list[str]) -> list[Persona]:
    """Keep the personas named in `wanted`, by short ID (`p07`) or full ID, in ID order."""
    known = {p.id for p in personas} | {p.short_id for p in personas}
    unknown = [w for w in wanted if w not in known]
    if unknown:
        raise PersonaError(f"unknown persona(s): {', '.join(unknown)}")
    return [p for p in personas if p.id in wanted or p.short_id in wanted]

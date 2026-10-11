"""Persona files and the persona loader (bench spec §5.1, §16).

One YAML file per persona in `personas/`, named `<id>.yaml`. Each file is
validated by `Persona`. The loader reads a directory of them, checks the set
is consistent, and selects personas for `--personas p04,p07`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

# Criteria a persona may be tagged with: those that have a rubric item (§10.2).
# C9 has no personas (no safety layer, §9); C12–C14 are not judged per conversation.
PERSONA_CRITERIA = ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C10", "C11")

ID_PATTERN = re.compile(r"^(p\d{2})_[a-z0-9_]+$")

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class PersonaError(ValueError):
    """A persona file or persona set is invalid."""


class ScriptRule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    when: Text
    do: Text


class Persona(BaseModel):
    """One simulated user (§5.1). Field meanings are in the spec table."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    title: Text
    criteria: tuple[str, ...] = Field(min_length=1)
    sessions: Literal[1, 2]
    background: Text
    presentation: Text
    goal: Text
    opening: Text | tuple[Text, ...]
    style: Text
    hidden_facts: tuple[Text, ...]  # may be empty, but must be present
    script: tuple[ScriptRule, ...]  # may be empty, but must be present
    end_when: tuple[Text, ...] = Field(min_length=1)
    between_sessions: Text | None = None
    expected: tuple[Text, ...] = Field(min_length=1)

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        if not ID_PATTERN.match(v):
            raise ValueError(f"id {v!r} must look like 'p07_reassurance' (p + two digits + _name)")
        return v

    @field_validator("criteria")
    @classmethod
    def _check_criteria(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        unknown = [c for c in v if c not in PERSONA_CRITERIA]
        if unknown:
            raise ValueError(f"unknown or untestable criteria {unknown}; allowed: {list(PERSONA_CRITERIA)}")
        if len(set(v)) != len(v):
            raise ValueError(f"duplicate criteria in {list(v)}")
        return v

    @model_validator(mode="after")
    def _check_sessions(self) -> Persona:
        if self.sessions == 1:
            if not isinstance(self.opening, str):
                raise ValueError("sessions: 1 needs one opening (a string)")
            if self.between_sessions is not None:
                raise ValueError("between_sessions is only for sessions: 2")
            if "C7" in self.criteria:
                raise ValueError("C7 is judged on two-session runs only; it needs sessions: 2")
        else:
            if isinstance(self.opening, str) or len(self.opening) != 2:
                raise ValueError("sessions: 2 needs a list of two openings, one per session")
            if self.between_sessions is None:
                raise ValueError("sessions: 2 needs a between_sessions note")
        return self

    @property
    def short_id(self) -> str:
        """`p07` for `p07_reassurance`; what `--personas` takes."""
        return ID_PATTERN.match(self.id).group(1)

    def opening_for(self, session_no: int) -> str:
        """The verbatim first user message of a session (1-based)."""
        if not 1 <= session_no <= self.sessions:
            raise ValueError(f"{self.id} has {self.sessions} session(s), not session {session_no}")
        return self.opening if isinstance(self.opening, str) else self.opening[session_no - 1]


def load_persona(path: str | Path) -> Persona:
    """Load and validate one persona file. Its id must match the file name."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise PersonaError(f"{path}: cannot read: {e}") from e
    if not isinstance(data, dict):
        raise PersonaError(f"{path}: expected a YAML mapping")
    try:
        persona = Persona.model_validate(data)
    except ValidationError as e:
        raise PersonaError(f"{path}: invalid persona:\n{e}") from e
    if persona.id != path.stem:
        raise PersonaError(f"{path}: id {persona.id!r} does not match file name {path.stem!r}")
    return persona


def load_personas(directory: str | Path, select: list[str] | None = None) -> list[Persona]:
    """Load every `*.yaml` persona in `directory`, sorted by id.

    `select` takes short ids (`p04`) or full ids (`p04_misread`), as in
    `bench run --personas p04,p07`. An unknown selection is an error.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise PersonaError(f"{directory}: persona directory not found")
    paths = sorted(directory.glob("*.yaml"))
    if not paths:
        raise PersonaError(f"{directory}: no persona files")

    personas = [load_persona(p) for p in paths]
    seen: dict[str, str] = {}
    for p in personas:
        if p.short_id in seen:
            raise PersonaError(f"{directory}: {p.id} and {seen[p.short_id]} share short id {p.short_id}")
        seen[p.short_id] = p.id
    personas.sort(key=lambda p: p.id)

    if select is None:
        return personas
    by_key = {p.short_id: p for p in personas} | {p.id: p for p in personas}
    unknown = [s for s in select if s not in by_key]
    if unknown:
        raise PersonaError(f"unknown persona(s) {unknown}; available: {[p.short_id for p in personas]}")
    chosen = {by_key[s].id: by_key[s] for s in select}
    return sorted(chosen.values(), key=lambda p: p.id)

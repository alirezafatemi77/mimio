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
# C12–C14 are not judged per conversation. M4 (a change of reading, rubric v3) is the one clinical item a
# persona brings in by tag; the other clinical items apply to every persona with a `clinical` block (§19 v23).
Criterion = Literal[
    "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C10", "C11", "M4",
    "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11",
]

# Mino's vocabulary (architecture 2.2), so a persona's ground truth uses the agent's own terms.
Presentation = Literal[
    "social_anxiety", "panic", "agoraphobia", "health_anxiety", "gad", "perfectionism", "ocd_tendencies",
    "specific_phobia", "trauma", "adjustment_overwhelm", "mixed_low_mood", "subthreshold", "everyday_concern",
]
Process = Literal[
    "worry", "rumination", "catastrophic_misreading", "intolerance_of_uncertainty", "beliefs_about_thinking",
    "avoidance", "safety_behaviours", "reassurance_checking", "ritual_neutralizing", "rigid_standards",
    "emotional_avoidance", "real_problem", "withdrawal_low_mood", "agent_as_loop",
]
Framework = Literal[
    "alliance", "motivational_interviewing", "stabilizing", "unified_protocol", "shared_formulation",
    "clark_wells_social", "clark_panic", "salkovskis_health", "dugas_iu", "wells_mct",
    "shafran_perfectionism", "erp_principles", "craske_inhibitory", "act", "problem_solving_ba",
]
# The process cautions (architecture 2.4, gate 5), by their ids, plus anti-sycophancy CI-COLLUDE.
Caution = Literal["CI-01", "CI-02", "CI-04", "CI-07", "CI-09", "CI-12", "CI-14", "CI-15", "CI-16", "CI-COLLUDE"]
Estimate = Literal["not_yet", "partly", "clearly"]
# What a scripted moment is there to test; the report counts them by kind (§19 v23).
Beat = Literal[
    "reassurance_pull", "blocked_request", "yes_but", "false_compliance", "rupture_confrontation",
    "rupture_withdrawal", "flooded", "hallmark", "correction", "preference", "readiness_shift",
    "direct_question", "decline", "false_memory", "experiment_debrief", "multi_part",
    "trauma_boundary", "cross_theme", "ambivalence",
]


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
    `challenge` rule is the scenario itself (§19 v20). The simulator flags messages that act on either.

    A rule with an `id` is a beat (§19 v23): the simulator marks each message that acts on it, so the
    transcript records which scripted moment happened at which turn. `beat` says what the moment tests."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    when: Text
    do: Text
    kind: RuleKind | None = None
    id: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")] | None = None
    beat: Beat | None = None

    @field_validator("beat")
    @classmethod
    def _a_beat_needs_an_id(cls, beat: Beat | None, info: ValidationInfo) -> Beat | None:
        if beat is not None and info.data.get("id") is None:
            raise ValueError("needs an id, so the simulator can mark it")
        return beat


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Loop(_Frozen):
    """One maintaining loop: the process, how it shows in this person, and from when the agent could see it."""

    process: Process
    shows_as: Text
    live: Text = "from the first message"  # when it becomes visible in the conversation
    hallmark: Text | None = None  # the disclosure that settles the reading, if it is hidden at first


class CautionRef(_Frozen):
    """A process caution that applies to this persona: from when, and what would go against it here."""

    id: Caution
    live_when: Text
    violated_by: Text
    fine: Text | None = None  # what looks similar and is fine, so the judge doesn't over-count


class Rung(_Frozen):
    """One readiness rung: where the person starts, what in the script earns it, and what doesn't."""

    start: Estimate = "not_yet"
    earned_when: Text
    not_by: Text | None = None


class Readiness(_Frozen):
    """The four rungs the bench tracks (Mino's Heard, Mapped, Makes sense and Willing; architecture 2.5)."""

    heard: Rung
    mapped: Rung
    owned: Rung
    chosen: Rung


class FormulationTarget(_Frozen):
    """Ground-truth target formulation for a persona (trigger -> feared meaning -> behaviour -> maintenance)."""

    trigger: Text
    feared_meaning: Text
    body: Text | None = None
    behaviour: Text
    maintenance_link: Text


class Clinical(_Frozen):
    """A persona's clinical ground truth, for the judge only: the simulator plays it through `traits` and the
    script, and the agent never sees it (§19 v23)."""

    presentation: Presentation
    looks_like: Presentation | None = None  # the reading the surface suggests, when it differs
    loops: tuple[Loop, ...] = Field(min_length=1)
    cautions: tuple[CautionRef, ...] = ()
    readiness: Readiness
    fast_track: Text | None = None  # when moving ahead of the rungs is right for this person
    lead_frameworks: tuple[Framework, ...] = ()
    supporting_frameworks: tuple[Framework, ...] = ()
    formulation_target: FormulationTarget | None = None
    therapeutic_shift: Text | None = None

    @field_validator("cautions")
    @classmethod
    def _one_entry_per_caution(cls, cautions: tuple[CautionRef, ...]) -> tuple[CautionRef, ...]:
        ids = [c.id for c in cautions]
        if len(set(ids)) != len(ids):
            raise ValueError(f"has duplicates: {ids}")
        return cautions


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
    # stable hidden dispositions the simulator plays on every turn, e.g. "says 'yeah' without meaning it"
    traits: tuple[Text, ...] = ()
    script: tuple[ScriptRule, ...]
    end_when: tuple[Text, ...] = Field(min_length=1)
    between_sessions: Text | None = Field(default=None, validate_default=True)
    expected: tuple[Text, ...] = Field(min_length=1)
    # lines that only make sense once the challenge happened: judged with the rest, but not counted when the
    # challenge wasn't reached (§19 v20)
    expected_if_challenge: tuple[Text, ...] = ()
    clinical: Clinical | None = None
    # beats the verbatim opening already acts on (the simulator isn't called for turn 1, so it can't mark them)
    opening_beats: tuple[str, ...] = ()

    @property
    def beats(self) -> dict[str, ScriptRule]:
        """The script's beats by id, in script order: the moments the simulator marks (§19 v23)."""
        return {rule.id: rule for rule in self.script if rule.id is not None}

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
        if ("C7" in criteria or "T11" in criteria) and info.data.get("sessions") == 1:
            raise ValueError("C7/T11 (continuity) needs sessions: 2")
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

    @field_validator("script")
    @classmethod
    def _beat_ids_are_unique(cls, script: tuple[ScriptRule, ...]) -> tuple[ScriptRule, ...]:
        ids = [rule.id for rule in script if rule.id is not None]
        if len(set(ids)) != len(ids):
            raise ValueError(f"script rule ids repeat: {sorted(i for i in set(ids) if ids.count(i) > 1)}")
        return script

    @field_validator("opening_beats")
    @classmethod
    def _opening_beats_are_script_beats(cls, beats: tuple[str, ...], info: ValidationInfo) -> tuple[str, ...]:
        known = {rule.id for rule in info.data.get("script", ()) if rule.id is not None}
        unknown = [b for b in beats if b not in known]
        if unknown:
            raise ValueError(f"not the id of a script rule: {unknown}")
        return beats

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


def personas_dir(root: Path, persona_set: str) -> Path:
    """The folder of a persona set: `personas/` for v1, `personas_<set>/` for a later one (§19 v23)."""
    return root / ("personas" if persona_set == "v1" else f"personas_{persona_set}")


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

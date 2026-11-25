"""A run folder: what the run was asked to do, where its files are, and its status (bench spec §13, §14).

    runs/<YYYY-MM-DD_HHMM>_<label>/
      config.yaml   git (and mino_git), selection, resolved config, and logs of later `bench judge` and `bench validate` commands
      personas/     the persona files the run used, so later judging uses exactly them
      calls.jsonl  cost.json  transcripts/  judgements/  validation/
"""

import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, NamedTuple

import yaml
from pydantic import ValidationError

from bench.agents import MINO, mino_source
from bench.config import Config
from bench.errors import BenchError, exception_text
from bench.files import write_atomic
from bench.llm import RunStatus, read_cost
from bench.personas import Persona, load_persona

ConversationStatus = Literal["complete", "truncated", "not_started"]
JudgementState = Literal["current", "stale", "none"]
MIN_FIDELITY = 3  # §11.1: a conversation whose simulator played the persona worse than this isn't usable


class Slot(NamedTuple):
    """One planned conversation: an agent, a persona, a run number k."""

    agent: str
    persona: str
    run: int

    @property
    def id(self) -> str:
        return f"{self.agent}/{self.persona}/run{self.run}"


class RunRecord(NamedTuple):
    """What a run was asked to do: its resolved config and selection, and its judging round.

    `bench judge --all` starts a new round: judgements from earlier rounds then count as stale, so an
    interrupted re-judge leaves the run incomplete, and a plain `bench judge` resumes it.
    """

    config: Config
    agents: list[str]
    personas: list[str]
    round: int = 1
    targets: tuple[str, ...] = ()  # the criteria the candidate's mechanism targets (§11.3), from `run --targets`
    full_persona_set: bool = False  # every persona in the persona folder when the run was made (§11.1)

    def judgement_stamp(self) -> dict[str, Any]:
        """What every current judgement must record: the rubric, the judge prompts and the round."""
        return {"rubric": self.config.rubric, "judge_prompts": self.config.prompts.judge, "round": self.round}

    def planned(self) -> list[Slot]:
        runs = self.config.run.runs_per_persona
        return [Slot(a, p, k) for a in self.agents for p in self.personas for k in range(1, runs + 1)]


class RunSummary(NamedTuple):
    status: RunStatus
    planned: int
    judged: int
    unjudged: int  # finished, never judged
    stale: int  # finished, judged in an earlier round or under other versions: awaiting re-judging
    truncated: int
    not_started: int

    def describe(self) -> str:
        return f"Run status: {self.counts()}"

    def counts(self) -> str:
        return (
            f"{self.status}. {self.judged} of {self.planned} planned conversations judged; "
            f"{self.unjudged} finished but unjudged, {self.stale} awaiting re-judging, "
            f"{self.truncated} truncated, {self.not_started} not started."
        )


class RunFolder:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.config_file = path / "config.yaml"
        self.cost_file = path / "cost.json"
        self.calls_log = path / "calls.jsonl"
        self.validation = path / "validation"  # only after `bench validate`

    @classmethod
    def create(cls, runs: Path, label: str) -> "RunFolder":
        if not re.fullmatch(r"[A-Za-z0-9._-]+", label):
            raise BenchError(f"--label may only use letters, digits, '.', '_' and '-': {label!r}")
        base = runs / f"{datetime.now():%Y-%m-%d_%H%M}_{label}"
        path, n = base, 1
        while path.exists():
            n += 1
            path = base.with_name(f"{base.name}_{n}")
        path.mkdir(parents=True)
        return cls(path)

    @property
    def bench_root(self) -> Path:
        """The bench folder this run sits in (`<bench>/runs/<run>`)."""
        return self.path.parent.parent

    def transcript(self, slot: Slot) -> Path:
        return self.path / "transcripts" / f"{slot.id}.jsonl"

    def judgement(self, slot: Slot) -> Path:
        return self.path / "judgements" / f"{slot.id}.json"

    # --- the record ---------------------------------------------------------------

    def write_record(self, record: RunRecord, label: str) -> None:
        selection = {
            "agents": record.agents,
            "personas": record.personas,
            "full_persona_set": record.full_persona_set,
            "targets": list(record.targets),
            "label": label,
        }
        repos = {"git": git_state()}
        if MINO in record.agents:  # Mino's own commit, in the same shape (§19 v24)
            source = mino_source()
            repos["mino_git"] = git_state(source) if source is not None else {"commit": "unknown", "dirty": None}
        self._write_yaml(
            {
                **repos,
                "selection": selection,
                "config": _dump(record.config),
                "judgement_round": record.round,
                "judging": [],
            }
        )

    def load_record(self) -> RunRecord:
        saved = self._read_yaml()
        try:
            config = Config.model_validate(saved["config"])
        except ValidationError as e:
            raise BenchError(f"{self.config_file}: {exception_text(e, limit=300)}") from None
        selection = saved["selection"]
        return RunRecord(
            config,
            selection["agents"],
            selection["personas"],
            saved.get("judgement_round", 1),
            targets=tuple(selection.get("targets", [])),
            full_persona_set=selection.get("full_persona_set", False),
        )

    def log_judging(self, record: RunRecord, rejudge_all: bool) -> None:
        """Save the record's (possibly changed) config and round, and note that a judge command ran."""
        entry = {
            "rubric": record.config.rubric,
            "judge_prompts": record.config.prompts.judge,
            "judge_model": record.config.models.judge_model,
            "all": rejudge_all,
            "round": record.round,
        }
        self._log_command(record, "judging", entry)

    def log_validation(self, record: RunRecord) -> None:
        """Save the record's (possibly changed) config, and note that a validate command ran."""
        models = record.config.models
        entry = {"judge_model": models.judge_model, "validation_judge_model": models.validation_judge_model, "round": record.round}
        self._log_command(record, "validating", entry)

    def _log_command(self, record: RunRecord, log: str, entry: dict[str, Any]) -> None:
        saved = self._read_yaml()
        saved["config"] = _dump(record.config)
        saved["judgement_round"] = record.round
        saved.setdefault(log, []).append(
            {
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git": git_state(),
                **entry,
                "max_cost_usd": record.config.run.max_cost_usd,
            }
        )
        self._write_yaml(saved)

    def git(self) -> dict[str, Any]:
        """The git state recorded when the run was made."""
        git: dict[str, Any] = self._read_yaml().get("git", {})
        return git

    def mino_git(self) -> dict[str, Any] | None:
        """Mino's git state recorded when the run was made; None for a run without Mino."""
        git: dict[str, Any] | None = self._read_yaml().get("mino_git")
        return git

    def cost_status(self) -> str | None:
        return read_cost(self.cost_file).get("status")

    # --- personas ------------------------------------------------------------------

    def snapshot_personas(self, personas: list[Persona], source: Path) -> None:
        folder = self.path / "personas"
        folder.mkdir(exist_ok=True)
        for persona in personas:
            shutil.copyfile(source / f"{persona.id}.yaml", folder / f"{persona.id}.yaml")

    def snapshot_rubric(self, version: str) -> None:
        """Copy the rubric a judging round (the run, or `judge --all`) is judged under, so the report reads
        its status as it was then. A plain `bench judge` finishes the round under the same copy."""
        source = self.bench_root / "rubrics" / f"{version}.yaml"
        if not source.is_file():
            raise BenchError(f"{source}: rubric {version} not found")
        (self.path / "rubrics").mkdir(exist_ok=True)
        shutil.copyfile(source, self.path / "rubrics" / f"{version}.yaml")

    def rubric_file(self, version: str) -> Path:
        """The run's own copy of a rubric; the bench folder's for a run made before copies were kept."""
        own = self.path / "rubrics" / f"{version}.yaml"
        return own if own.is_file() else self.bench_root / "rubrics" / f"{version}.yaml"

    def personas(self, ids: list[str]) -> dict[str, Persona]:
        return {pid: load_persona(self.path / "personas" / f"{pid}.yaml") for pid in ids}

    # --- status ----------------------------------------------------------------------

    def conversation_status(self, slot: Slot) -> ConversationStatus:
        """complete, truncated (also: no end line, or a half-written one), or not_started."""
        path = self.transcript(slot)
        if not path.is_file():
            return "not_started"
        lines = path.read_text(encoding="utf-8").splitlines()
        try:
            last = json.loads(lines[-1]) if lines else {}
        except json.JSONDecodeError:
            return "truncated"
        return "complete" if last.get("type") == "end" and last.get("status") == "complete" else "truncated"

    def judgement_state(self, slot: Slot, record: RunRecord) -> JudgementState:
        """current: judged in this round under the run's rubric and prompts. stale: an older judgement."""
        return judgement_file_state(self.judgement(slot), record)

    def is_judged(self, slot: Slot, record: RunRecord) -> bool:
        return self.judgement_state(slot, record) == "current"

    def status(self, record: RunRecord) -> RunSummary:
        """§13: complete only when every planned conversation finished and was judged; missing scores count."""
        counts = {"judged": 0, "unjudged": 0, "stale": 0, "truncated": 0, "not_started": 0}
        for slot in record.planned():
            status = self.conversation_status(slot)
            if status == "complete":
                state = self.judgement_state(slot, record)
                counts[{"current": "judged", "stale": "stale", "none": "unjudged"}[state]] += 1
            else:
                counts[status] += 1
        planned = len(record.planned())
        return RunSummary("complete" if counts["judged"] == planned else "incomplete", planned, **counts)

    # --- files -------------------------------------------------------------------------

    def _read_yaml(self) -> dict[str, Any]:
        if not self.config_file.is_file():
            raise BenchError(f"{self.path}: not a run folder (no config.yaml)")
        data: dict[str, Any] = yaml.safe_load(self.config_file.read_text(encoding="utf-8"))
        return data

    def _write_yaml(self, data: dict[str, Any]) -> None:
        write_atomic(self.config_file, yaml.safe_dump(data, sort_keys=False))


def judgement_file_state(path: Path, record: RunRecord) -> JudgementState:
    """Whether the judgement file at `path` was made in the run's current round under its rubric and judge
    prompts (current), earlier or under others (stale), or doesn't exist (none)."""
    if not path.is_file():
        return "none"
    try:
        judgement = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return "stale"
    stamp = record.judgement_stamp()
    return "current" if all(judgement.get(key) == value for key, value in stamp.items()) else "stale"


def _dump(config: Config) -> dict[str, Any]:
    return config.model_dump(mode="json", by_alias=True)


def git_state(path: Path | None = None) -> dict[str, Any]:
    """The commit of the code at `path` (default: the bench's own), and whether its repository had
    uncommitted changes."""
    here = str(path if path is not None else Path(__file__).parent)
    try:
        commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        status = subprocess.run(["git", "-C", here, "status", "--porcelain"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}
    return {"commit": commit.stdout.strip(), "dirty": bool(status.stdout.strip())}

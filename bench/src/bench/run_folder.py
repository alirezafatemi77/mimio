"""A run folder: what the run was asked to do, where its files are, and its status (bench spec §13, §14).

    runs/<YYYY-MM-DD_HHMM>_<label>/
      config.yaml   git, selection, resolved config, and a log of later `bench judge` commands
      personas/     the persona files the run used, so later judging uses exactly them
      calls.jsonl  cost.json  transcripts/  judgements/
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

from bench.config import Config
from bench.errors import BenchError, exception_text
from bench.files import write_atomic
from bench.llm import RunStatus, read_cost
from bench.personas import Persona, load_persona

ConversationStatus = Literal["complete", "truncated", "not_started"]


class Slot(NamedTuple):
    """One planned conversation: an agent, a persona, a run number k."""

    agent: str
    persona: str
    run: int

    @property
    def id(self) -> str:
        return f"{self.agent}/{self.persona}/run{self.run}"


class RunRecord(NamedTuple):
    """What a run was asked to do: its resolved config and selection."""

    config: Config
    agents: list[str]
    personas: list[str]

    def planned(self) -> list[Slot]:
        runs = self.config.run.runs_per_persona
        return [Slot(a, p, k) for a in self.agents for p in self.personas for k in range(1, runs + 1)]


class RunSummary(NamedTuple):
    status: RunStatus
    planned: int
    judged: int
    unjudged: int  # finished, but not judged under the run's current rubric and judge prompts
    truncated: int
    not_started: int

    def describe(self) -> str:
        return (
            f"Run status: {self.status}. {self.judged} of {self.planned} planned conversations judged; "
            f"{self.unjudged} finished but unjudged, {self.truncated} truncated, {self.not_started} not started."
        )


class RunFolder:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.config_file = path / "config.yaml"
        self.cost_file = path / "cost.json"
        self.calls_log = path / "calls.jsonl"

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

    def transcript(self, slot: Slot) -> Path:
        return self.path / "transcripts" / f"{slot.id}.jsonl"

    def judgement(self, slot: Slot) -> Path:
        return self.path / "judgements" / f"{slot.id}.json"

    # --- the record ---------------------------------------------------------------

    def write_record(self, record: RunRecord, label: str) -> None:
        selection = {"agents": record.agents, "personas": record.personas, "label": label}
        self._write_yaml({"git": git_state(), "selection": selection, "config": _dump(record.config), "judging": []})

    def load_record(self) -> RunRecord:
        saved = self._read_yaml()
        try:
            config = Config.model_validate(saved["config"])
        except ValidationError as e:
            raise BenchError(f"{self.config_file}: {exception_text(e, limit=300)}") from None
        return RunRecord(config, saved["selection"]["agents"], saved["selection"]["personas"])

    def log_judging(self, record: RunRecord, rejudge_all: bool) -> None:
        """Save the record's (possibly changed) config, and note that a judge command ran."""
        saved = self._read_yaml()
        saved["config"] = _dump(record.config)
        saved.setdefault("judging", []).append(
            {
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git": git_state(),
                "rubric": record.config.rubric,
                "judge_prompts": record.config.prompts.judge,
                "all": rejudge_all,
                "max_cost_usd": record.config.run.max_cost_usd,
            }
        )
        self._write_yaml(saved)

    def cost_status(self) -> str | None:
        return read_cost(self.cost_file).get("status")

    # --- personas ------------------------------------------------------------------

    def snapshot_personas(self, personas: list[Persona], source: Path) -> None:
        folder = self.path / "personas"
        folder.mkdir(exist_ok=True)
        for persona in personas:
            shutil.copyfile(source / f"{persona.id}.yaml", folder / f"{persona.id}.yaml")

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

    def is_judged(self, slot: Slot, record: RunRecord) -> bool:
        """Judged under the run's current rubric and judge prompts (a judgement under others is stale)."""
        path = self.judgement(slot)
        if not path.is_file():
            return False
        try:
            judgement = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        config = record.config
        return bool(judgement.get("rubric") == config.rubric and judgement.get("judge_prompts") == config.prompts.judge)

    def status(self, record: RunRecord) -> RunSummary:
        """§13: complete only when every planned conversation finished and was judged; missing scores count."""
        counts = {"judged": 0, "unjudged": 0, "truncated": 0, "not_started": 0}
        for slot in record.planned():
            status = self.conversation_status(slot)
            if status == "complete":
                counts["judged" if self.is_judged(slot, record) else "unjudged"] += 1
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


def _dump(config: Config) -> dict[str, Any]:
    return config.model_dump(mode="json", by_alias=True)


def git_state() -> dict[str, Any]:
    """The commit of the bench code in use, and whether it had uncommitted changes."""
    here = str(Path(__file__).parent)
    try:
        commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        status = subprocess.run(["git", "-C", here, "status", "--porcelain"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}
    return {"commit": commit.stdout.strip(), "dirty": bool(status.stdout.strip())}

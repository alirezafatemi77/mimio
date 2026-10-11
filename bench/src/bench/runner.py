"""Plays personas against agents and writes the run folder; judges a run again later (bench spec §3, §13, §14)."""

import json
import re
import subprocess
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

import yaml
from pydantic import ValidationError

from bench.agents import check_agent_names, make_agent
from bench.agents.base import Agent, Usage
from bench.config import Config, RunSettings
from bench.errors import BenchError, exception_text
from bench.files import read_prompt
from bench.judge import Judge, Stopped, load_judge_prompts
from bench.llm import BudgetExhausted, LLMClient, Provider, RoleSpend, RunStatus
from bench.personas import Persona, load_personas, select_personas
from bench.rubric import load_rubric, rubric_path
from bench.simulator import Conversation, Simulator


def resolve_selection(
    config: Config, root: Path, agent_names: list[str], persona_ids: list[str] | None, runs: int | None
) -> tuple[Config, list[Persona]]:
    """Check agents and prices, load and select personas, and put `--runs` into the config.

    Shared by `run` and `run --dry-run`.
    """
    if runs is not None:
        if runs < 1:
            raise BenchError("--runs must be at least 1")
        config = config.model_copy(update={"run": config.run.model_copy(update={"runs_per_persona": runs})})
    check_agent_names(agent_names)
    unpriced = config.unpriced_models()
    if unpriced:
        raise BenchError(f"no price in prices_usd_per_mtok for: {', '.join(unpriced)}")
    personas = load_personas(root / "personas")
    if persona_ids:
        personas = select_personas(personas, persona_ids)
    return config, personas


class RunRecord(NamedTuple):
    """What a run was asked to do: its resolved config and selection (saved in the run's config.yaml)."""

    config: Config
    agents: list[str]
    personas: list[str]

    def planned(self) -> list[tuple[str, str, int]]:
        """Every planned conversation: (agent, persona, run k)."""
        runs = self.config.run.runs_per_persona
        return [(a, p, k) for a in self.agents for p in self.personas for k in range(1, runs + 1)]


class RunSummary(NamedTuple):
    status: RunStatus
    planned: int
    judged: int
    unjudged: int  # finished, not judged yet
    truncated: int
    not_started: int

    def describe(self) -> str:
        return (
            f"Run status: {self.status}. {self.judged} of {self.planned} planned conversations judged; "
            f"{self.unjudged} finished but unjudged, {self.truncated} truncated, {self.not_started} not started."
        )


def run_bench(
    config: Config,
    root: Path,
    agent_names: list[str],
    persona_ids: list[str] | None,
    runs: int | None,
    label: str,
    provider: Provider,
) -> Path:
    """Play every selected persona x run x agent, `run.concurrency` at a time. Returns the run folder."""
    config, personas = resolve_selection(config, root, agent_names, persona_ids, runs)

    run_dir = _new_run_dir(root / "runs", label)
    record = RunRecord(config, agent_names, [p.id for p in personas])
    _write_config(run_dir, record, label)
    client = LLMClient(config, provider, run_dir / "calls.jsonl", run_dir / "cost.json")  # writes cost.json
    try:
        rubric = load_rubric(rubric_path(root, config.rubric))
        judge = Judge(client, rubric, load_judge_prompts(root, config.prompts.judge))
        prompts = SimulatorPrompts(
            template=read_prompt(root, config.prompts.simulator),
            note_template=(
                read_prompt(root, f"{config.prompts.simulator}_session_note")
                if any(p.sessions > 1 for p in personas)
                else ""
            ),
        )
        _play_all(config, root, run_dir, client, prompts, judge, agent_names, personas)
    finally:
        client.finish(run_status(run_dir, record).status)  # on every exit path
    return run_dir


def load_run(run_dir: Path, max_cost_usd: float | None = None) -> RunRecord:
    """A run folder's saved config and selection. `max_cost_usd` raises (or sets) its cap."""
    path = run_dir / "config.yaml"
    if not path.is_file():
        raise BenchError(f"{run_dir}: not a run folder (no config.yaml)")
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        config = Config.model_validate(saved["config"])
        if max_cost_usd is not None:  # validated like bench.yaml: a finite amount above 0
            run = RunSettings.model_validate({**config.run.model_dump(), "max_cost_usd": max_cost_usd})
            config = config.model_copy(update={"run": run})
    except ValidationError as e:
        raise BenchError(f"{path}: {exception_text(e, limit=300)}") from None
    return RunRecord(config, saved["selection"]["agents"], saved["selection"]["personas"])


def judge_bench(run_dir: Path, record: RunRecord, provider: Provider, rejudge_all: bool) -> RunSummary:
    """Judge a run's finished conversations that have no judgement (all of them with `rejudge_all`).

    Plays no new conversation. Spend carries on from the run's cost.json, under the run's cap. The bench
    folder is the run folder's grandparent (`bench/runs/<run>`); prompts and rubric are read at the
    versions the run recorded.
    """
    root = run_dir.parent.parent
    config = record.config
    personas = {p.id: p for p in load_personas(root / "personas")}
    unknown = [p for p in record.personas if p not in personas]
    if unknown:
        raise BenchError(f"personas from this run are no longer in {root / 'personas'}: {', '.join(unknown)}")
    client = LLMClient(config, provider, run_dir / "calls.jsonl", run_dir / "cost.json", spent=_spent_so_far(run_dir))
    try:
        judge = Judge(client, load_rubric(rubric_path(root, config.rubric)), load_judge_prompts(root, config.prompts.judge))
        todo = [
            slot
            for slot in record.planned()
            if _conversation_status(run_dir, slot) == "complete" and (rejudge_all or not _judgement(run_dir, slot).exists())
        ]
        stop = threading.Event()
        failures: list[str] = []

        def judge_one(slot: tuple[str, str, int]) -> None:
            if stop.is_set():
                return
            try:
                client.check_budget()
                judge.judge(personas[slot[1]], _transcript(run_dir, slot), _judgement(run_dir, slot), stop)
            except Stopped:
                pass
            except Exception as e:
                stop.set()
                failures.append(f"{_slot_id(slot)}: {exception_text(e)}")

        _in_parallel(judge_one, todo, config.run.concurrency, stop)
        _raise_if_failed(failures, "judging stopped")
        return run_status(run_dir, record)
    finally:
        client.finish(run_status(run_dir, record).status)


def run_status(run_dir: Path, record: RunRecord) -> RunSummary:
    """§13: complete only when every planned conversation finished and was judged. Missing scores still count."""
    counts = {"judged": 0, "unjudged": 0, "truncated": 0, "not_started": 0}
    for slot in record.planned():
        status = _conversation_status(run_dir, slot)
        if status == "complete":
            counts["judged" if _judgement(run_dir, slot).exists() else "unjudged"] += 1
        else:
            counts[status] += 1
    planned = len(record.planned())
    return RunSummary("complete" if counts["judged"] == planned else "incomplete", planned, **counts)


def _conversation_status(run_dir: Path, slot: tuple[str, str, int]) -> str:
    """complete, truncated (including a transcript with no end line), or not_started."""
    path = _transcript(run_dir, slot)
    if not path.is_file():
        return "not_started"
    lines = path.read_text(encoding="utf-8").splitlines()
    last = json.loads(lines[-1]) if lines else {}
    return "complete" if last.get("type") == "end" and last.get("status") == "complete" else "truncated"


def _slot_id(slot: tuple[str, str, int]) -> str:
    agent, persona, k = slot
    return f"{agent}/{persona}/run{k}"


def _transcript(run_dir: Path, slot: tuple[str, str, int]) -> Path:
    return run_dir / "transcripts" / f"{_slot_id(slot)}.jsonl"


def _judgement(run_dir: Path, slot: tuple[str, str, int]) -> Path:
    return run_dir / "judgements" / f"{_slot_id(slot)}.json"


def _spent_so_far(run_dir: Path) -> dict[str, RoleSpend]:
    path = run_dir / "cost.json"
    if not path.is_file():
        return {}
    by_role = json.loads(path.read_text(encoding="utf-8")).get("by_role", {})
    return {role: RoleSpend.model_validate(spend) for role, spend in by_role.items()}


T = TypeVar("T")


def _in_parallel(work: Callable[[T], None], items: Sequence[T], concurrency: int, stop: threading.Event) -> None:
    """Run `work(item)` for every item, `concurrency` at a time. `work` handles its own errors and `stop`.

    Ctrl-C drops queued items, waits for running ones (they check `stop`) and re-raises. Waits on the
    futures, not thread joins: on Python 3.11 a join interrupted by Ctrl-C can return while the thread
    still runs, so the command would "end" with work still writing and spending.
    """
    pool = ThreadPoolExecutor(max_workers=concurrency)
    futures = [pool.submit(work, item) for item in items]
    try:
        wait(futures)
    except BaseException:
        stop.set()
        for future in futures:
            future.cancel()  # only queued ones can be cancelled
        wait(futures)
        raise
    finally:
        pool.shutdown(wait=False)
    uncaught = [e for e in (future.exception() for future in futures) if e is not None]
    if uncaught:
        raise uncaught[0]  # anything `work` couldn't catch


def _raise_if_failed(failures: list[str], what: str) -> None:
    if failures:
        more = f" (and {len(failures) - 1} more)" if len(failures) > 1 else ""
        raise BenchError(f"{what}: {failures[0]}{more}")


def _play_all(
    config: Config,
    root: Path,
    run_dir: Path,
    client: LLMClient,
    prompts: "SimulatorPrompts",
    judge: Judge,
    agent_names: list[str],
    personas: list[Persona],
) -> None:
    """Play and judge every conversation, `run.concurrency` at a time. Raises `BenchError` if the run stopped."""
    # The run stops on the first failure, cap stop or Ctrl-C: conversations not yet started never start,
    # and running ones stop at their next turn.
    stop = threading.Event()
    failures: list[str] = []

    def play_one(job: tuple[str, Persona, int]) -> None:
        agent_name, persona, k = job
        if stop.is_set():
            return
        slot = (agent_name, persona.id, k)
        try:
            client.check_budget()  # spend may have reached the cap without any call failing yet
            agent = make_agent(agent_name, client, config, root / "prompts")  # fresh per persona run
            simulator = Simulator(
                client, persona, template=prompts.template, note_template=prompts.note_template, max_turns=config.run.max_turns
            )
            transcript = _transcript(run_dir, slot)
            user_id = f"{persona.id}/run{k}"  # the same in every session, so an agent can recognise a returning user
            if _play(agent, simulator, transcript, user_id, persona.sessions, config.run.max_turns, stop):
                # judged as soon as it finishes, under the cap; a truncated conversation never is
                judge.judge(persona, transcript, _judgement(run_dir, slot), stop)
        except Stopped:  # the run is stopping: judging gave up, the conversation stays unjudged
            pass
        except Exception as e:
            stop.set()
            failures.append(f"{_slot_id(slot)}: {exception_text(e)}")

    # Conversations share nothing but the LLM client (and its budget and call log).
    jobs = [(a, p, k) for a in agent_names for p in personas for k in range(1, config.run.runs_per_persona + 1)]
    _in_parallel(play_one, jobs, config.run.concurrency, stop)
    _raise_if_failed(failures, "run stopped")


class SimulatorPrompts(NamedTuple):
    template: str
    note_template: str  # session 2's note; empty when no persona has a second session


class _RunStopping(Exception):
    """Another conversation failed, hit the cap, or the user pressed Ctrl-C."""


def _play(
    agent: Agent,
    simulator: Simulator,
    transcript: Path,
    user_id: str,
    sessions: int,
    max_turns: int,
    stop: threading.Event,
) -> bool:
    """Play every session of one persona run into one transcript. Turn numbers restart each session.

    Returns whether the conversation finished (False: truncated because the run is stopping).
    """
    transcript.parent.mkdir(parents=True, exist_ok=True)
    earlier: Conversation = []  # what was said in the sessions before
    with transcript.open("w", encoding="utf-8") as out:

        def write(line: dict[str, Any]) -> None:
            out.write(json.dumps(line) + "\n")
            out.flush()

        try:
            for session in range(1, sessions + 1):
                agent.start_session(user_id, session)
                simulator.start_session(session, earlier)
                conversation: Conversation = []
                ended_by = "max_turns"
                for turn in range(1, max_turns + 1):
                    if stop.is_set():
                        raise _RunStopping
                    sim = simulator.next_message(turn, conversation)
                    if sim.ended and not sim.text:
                        ended_by = "simulator"  # left without a last message
                        break
                    write(_message(session, turn, "user", sim.text, sim.usage, {}))
                    conversation.append(("user", sim.text))
                    # The agent answers every message, the last one too, so any agent with memory has the
                    # whole session (§8: the full session-1 transcript in session 2).
                    reply = agent.respond(sim.text)
                    write(_message(session, turn, "agent", reply.reply, reply.usage, reply.meta))
                    conversation.append(("agent", reply.reply))
                    if sim.ended:
                        ended_by = "simulator"  # the person left after that reply
                        break
                earlier += conversation
        except _RunStopping:  # not this conversation's failure: keep what happened, report nothing
            write({"type": "end", "status": "truncated", "ended_by": "stopped"})
            return False
        except Exception as e:  # the cap, or any provider or agent failure: keep what happened, stop the run
            end: dict[str, Any] = {"type": "end", "status": "truncated"}
            if isinstance(e, BudgetExhausted):
                end["ended_by"] = "cap"
            else:
                end.update(ended_by="error", error=exception_text(e, limit=200))
            write(end)
            raise
        write({"type": "end", "status": "complete", "ended_by": ended_by})
    return True


def _message(session: int, turn: int, role: str, text: str, usage: Usage, meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "message",
        "session": session,
        "turn": turn,
        "role": role,
        "text": text,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tokens_in": usage.tokens_in,
        "tokens_out": usage.tokens_out,
        "latency_ms": usage.latency_ms,
        "meta": meta,
    }


def _new_run_dir(runs: Path, label: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", label):
        raise BenchError(f"--label may only use letters, digits, '.', '_' and '-': {label!r}")
    base = runs / f"{datetime.now():%Y-%m-%d_%H%M}_{label}"
    run_dir, n = base, 1
    while run_dir.exists():
        n += 1
        run_dir = base.with_name(f"{base.name}_{n}")
    run_dir.mkdir(parents=True)
    return run_dir


def _write_config(run_dir: Path, record: RunRecord, label: str) -> None:
    selection = {"agents": record.agents, "personas": record.personas, "label": label}
    saved = {"git": _git_state(), "selection": selection, "config": record.config.model_dump(mode="json", by_alias=True)}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(saved, sort_keys=False), encoding="utf-8")


def _git_state() -> dict[str, Any]:
    """The commit of the bench code that made this run, and whether it had uncommitted changes."""
    here = str(Path(__file__).parent)
    try:
        commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        status = subprocess.run(["git", "-C", here, "status", "--porcelain"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}
    return {"commit": commit.stdout.strip(), "dirty": bool(status.stdout.strip())}

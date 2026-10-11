"""Plays personas against agents and writes the run folder (bench spec §3, §14)."""

import json
import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

import yaml

from bench.agents import check_agent_names, make_agent
from bench.agents.base import Agent, Usage
from bench.config import Config
from bench.errors import BenchError, exception_text
from bench.judge import Judge, load_judge_prompts
from bench.llm import BudgetExhausted, LLMClient, Provider, RunStatus
from bench.personas import Persona, load_personas, select_personas
from bench.rubric import load_rubric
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
    selection = {"agents": agent_names, "personas": [p.id for p in personas], "label": label}
    _write_config(run_dir, config, selection)
    client = LLMClient(config, provider, run_dir / "calls.jsonl", run_dir / "cost.json")  # writes cost.json
    status: RunStatus = "incomplete"
    try:
        rubric = load_rubric(root / "rubrics" / f"{config.rubric}.yaml")
        judge = Judge(client, rubric, load_judge_prompts(root, config.prompts.judge))
        prompts = SimulatorPrompts(
            template=read_prompt(root, config.prompts.simulator),
            note_template=(
                read_prompt(root, f"{config.prompts.simulator}_session_note")
                if any(p.sessions > 1 for p in personas)
                else ""
            ),
        )
        if _play_all(config, root, run_dir, client, prompts, judge, agent_names, personas):
            status = "complete"
    finally:
        # §13: complete only when every planned conversation finished and was judged; on every exit path.
        client.finish(status)
    return run_dir


def _play_all(
    config: Config,
    root: Path,
    run_dir: Path,
    client: LLMClient,
    prompts: "SimulatorPrompts",
    judge: Judge,
    agent_names: list[str],
    personas: list[Persona],
) -> bool:
    """Play and judge every conversation, `run.concurrency` at a time.

    Returns whether every planned conversation finished and was judged. Raises `BenchError` if the run
    stopped early.
    """
    # The run stops on the first failure, cap stop or Ctrl-C: conversations not yet started never start,
    # and running ones stop at their next turn.
    stop = threading.Event()
    failures: list[str] = []
    judged: list[str] = []

    def play_one(agent_name: str, persona: Persona, k: int) -> None:
        if stop.is_set():
            return
        conversation_id = f"{agent_name}/{persona.id}/run{k}"
        try:
            client.check_budget()  # spend may have reached the cap without any call failing yet
            agent = make_agent(agent_name, client, config, root / "prompts")  # fresh per persona run
            simulator = Simulator(
                client, persona, template=prompts.template, note_template=prompts.note_template, max_turns=config.run.max_turns
            )
            transcript = run_dir / "transcripts" / f"{conversation_id}.jsonl"
            user_id = f"{persona.id}/run{k}"  # the same in every session, so an agent can recognise a returning user
            if _play(agent, simulator, transcript, user_id, persona.sessions, config.run.max_turns, stop):
                # judged as soon as it finishes, under the cap; a truncated conversation never is
                judge.judge(persona, transcript, run_dir / "judgements" / f"{conversation_id}.json")
                judged.append(conversation_id)
        except Exception as e:
            stop.set()
            failures.append(f"{conversation_id}: {exception_text(e)}")

    # Conversations share nothing but the LLM client (and its budget and call log).
    # Wait on the futures, not thread joins: on Python 3.11 a join interrupted by Ctrl-C can return
    # while the thread still runs, so the run would "end" with a conversation still writing and spending.
    pool = ThreadPoolExecutor(max_workers=config.run.concurrency)
    futures = [
        pool.submit(play_one, agent_name, persona, k)
        for agent_name in agent_names
        for persona in personas
        for k in range(1, config.run.runs_per_persona + 1)
    ]
    try:
        wait(futures)
    except BaseException:  # Ctrl-C: drop queued conversations, let running ones stop at their next turn
        stop.set()
        for future in futures:
            future.cancel()  # only queued ones can be cancelled
        wait(futures)
        raise
    finally:
        pool.shutdown(wait=False)
    uncaught = [e for e in (future.exception() for future in futures) if e is not None]
    if uncaught:
        raise uncaught[0]  # anything play_one couldn't catch
    if failures:
        more = f" (and {len(failures) - 1} more)" if len(failures) > 1 else ""
        raise BenchError(f"run stopped: {failures[0]}{more}")
    return len(judged) == len(futures)


class SimulatorPrompts(NamedTuple):
    template: str
    note_template: str  # session 2's note; empty when no persona has a second session


def read_prompt(root: Path, name: str) -> str:
    path = root / "prompts" / f"{name}.md"
    if not path.is_file():
        raise BenchError(f"prompt not found: {path}")
    return path.read_text(encoding="utf-8")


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


def _write_config(run_dir: Path, config: Config, selection: dict[str, Any]) -> None:
    saved = {"git": _git_state(), "selection": selection, "config": config.model_dump(mode="json", by_alias=True)}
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

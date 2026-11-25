"""Plays personas against agents and writes the run folder (bench spec §3, §14)."""

import json
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

from bench.agents import check_agent_names, make_agent
from bench.agents.base import Agent, Usage
from bench.config import Config
from bench.errors import BenchError, exception_text
from bench.files import read_prompt
from bench.judge import Judge, judge_factory
from bench.llm import BudgetExhausted, LLMClient, Provider
from bench.parallel import raise_if_failed, run_in_parallel
from bench.personas import Persona, load_personas, personas_dir, select_personas
from bench.report import write_outputs_after
from bench.run_folder import RunFolder, RunRecord, Slot
from bench.simulator import Conversation, Simulator


def resolve_selection(
    config: Config, root: Path, agent_names: list[str], persona_ids: list[str] | None, runs: int | None
) -> tuple[Config, list[Persona], bool]:
    """Check agents and prices, load and select personas, and put `--runs` into the config. Also returns
    whether the selection is the whole persona folder (§11.1).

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
    every_persona = load_personas(personas_dir(root, config.run.persona_set))
    personas = select_personas(every_persona, persona_ids) if persona_ids else every_persona
    return config, personas, len(personas) == len(every_persona)


def run_bench(
    config: Config,
    root: Path,
    agent_names: list[str],
    persona_ids: list[str] | None,
    runs: int | None,
    label: str,
    provider: Provider,
    targets: tuple[str, ...] = (),
) -> Path:
    """Play every selected persona x run x agent, `run.concurrency` at a time. Returns the run folder."""
    config, personas, full_set = resolve_selection(config, root, agent_names, persona_ids, runs)

    folder = RunFolder.create(root / "runs", label)
    record = RunRecord(config, agent_names, [p.id for p in personas], targets=targets, full_persona_set=full_set)
    folder.write_record(record, label)
    folder.snapshot_personas(personas, personas_dir(root, config.run.persona_set))  # later judging uses exactly these
    folder.snapshot_rubric(config.rubric)  # the report reads its status as it was when judged
    client = LLMClient(config, provider, folder.calls_log, folder.cost_file)  # writes cost.json
    finished = False
    try:
        judge_for = judge_factory(root, config.rubric, config.prompts.judge, record.judgement_stamp())
        prompts = SimulatorPrompts(
            template=read_prompt(root, config.prompts.simulator),
            note_template=(
                read_prompt(root, f"{config.prompts.simulator}_session_note")
                if any(p.sessions > 1 for p in personas)
                else ""
            ),
        )
        _play_all(folder, record, {p.id: p for p in personas}, client, prompts, judge_for, root)
        finished = True
    finally:
        client.finish(folder.status(record).status)  # on every exit path
        write_outputs_after(folder, record, finished)
    return folder.path


def _play_all(
    folder: RunFolder,
    record: RunRecord,
    personas: dict[str, Persona],
    client: LLMClient,
    prompts: "SimulatorPrompts",
    judge_for: Callable[[LLMClient], Judge],
    root: Path,
) -> None:
    """Play and judge every planned conversation, `run.concurrency` at a time. Raises if the run stopped."""
    config = record.config
    stop = threading.Event()  # the first failure, cap stop or Ctrl-C: running conversations stop at their next turn

    def play_one(slot: Slot) -> None:
        persona = personas[slot.persona]
        client.check_budget()  # spend may have reached the cap without any call failing yet
        tagged = client.for_conversation(slot.id)  # its calls are tagged with this conversation
        agent = make_agent(slot.agent, tagged, config, root / "prompts")  # fresh per persona run
        simulator = Simulator(
            tagged, persona, template=prompts.template, note_template=prompts.note_template, max_turns=config.run.max_turns
        )
        user_id = f"{slot.persona}/run{slot.run}"  # the same in every session, so an agent can recognise a returning user
        if _play(agent, simulator, folder.transcript(slot), user_id, persona.sessions, config.run.max_turns, stop):
            # judged as soon as it finishes, under the cap; a truncated conversation never is
            judge_for(tagged).judge(persona, folder.transcript(slot), folder.judgement(slot), stop)

    # Conversations share nothing but the LLM client (and its budget and call log).
    failures = run_in_parallel(record.planned(), play_one, lambda slot: slot.id, config.run.concurrency, stop)
    raise_if_failed(failures, "run stopped")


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
                    write(_message(session, turn, "user", sim.text, sim.usage, {}) | _flags(sim.flags) | _beats(sim.beats))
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


def _flags(flags: tuple[str, ...] | None) -> dict[str, Any]:
    """A user message's flags: the marked rules it acted on. Left out when the prompt doesn't ask for them."""
    return {} if flags is None else {"flags": list(flags)}


def _beats(beats: tuple[str, ...] | None) -> dict[str, Any]:
    """A user message's beats: the ids of the scripted moments it acted on (§19 v23). Left out when the
    prompt doesn't ask for them."""
    return {} if beats is None else {"beats": list(beats)}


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

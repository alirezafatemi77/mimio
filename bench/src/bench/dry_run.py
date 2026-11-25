"""`bench run --dry-run`: model calls per role and an upper-bound cost, with no API calls (bench spec §13)."""

import math
from pathlib import Path

from pydantic import BaseModel

from bench.agents import MINO
from bench.config import Config, Role
from bench.judge import ERROR_LIMIT, RETRY, load_judge_prompts, persona_text
from bench.personas import Persona
from bench.rubric import load_rubric, rubric_path
from bench.simulator import render_prompt

CHARS_PER_TOKEN = 3  # English averages about 4 characters per token, so this overestimates on purpose
MESSAGE_OVERHEAD = 10  # tokens a chat format adds per message (role, separators); real formats use about 3-5
# Mino's notes request around the notes and the exchange (mino/notes.py), with the "nothing yet" placeholder
NOTES_FRAMING = "Notes so far:\nNONE\n\nLatest exchange:\nUser: \nAssistant: "


class RoleEstimate(BaseModel):
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0


def _tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def estimate(config: Config, root: Path, agent_names: list[str], personas: list[Persona]) -> dict[Role, RoleEstimate]:
    """Worst case: every session runs to `max_turns` and every message is `max_tokens` long.

    Every agent is estimated like the baseline: one call per turn with the full conversation, and the
    whole earlier session in a second session. Mino adds its notes call after each reply (§19 v24): its
    guidance, every note so far (earlier sessions included), each counted as a whole `max_tokens` reply,
    and the latest exchange. Every judge call is counted twice: it may be retried once.
    """
    prompts = root / "prompts"
    with_notes, notes_system = MINO in agent_names, 0
    if with_notes:
        from bench.agents.mino import notes_guidance  # imports `mino`, which `check_agent_names` found

        notes_system = _tokens(notes_guidance().strip())
    agent_system = _tokens((prompts / f"{config.prompts.baseline}.md").read_text())
    template = (prompts / f"{config.prompts.simulator}.md").read_text()
    sim_note = agent_note = 0
    if any(p.sessions > 1 for p in personas):  # session 2's framing: the simulator's note, the baseline's heading
        sim_note = _tokens((prompts / f"{config.prompts.simulator}_session_note.md").read_text())
        agent_note = _tokens((prompts / f"{config.prompts.baseline}_earlier.md").read_text())
    turns, agent_out, sim_out = config.run.max_turns, config.max_tokens.agent, config.max_tokens.user_sim
    agent, sim, judge, notes = RoleEstimate(), RoleEstimate(), RoleEstimate(), RoleEstimate()
    rubric = load_rubric(rubric_path(root, config.rubric))
    judge_prompts = load_judge_prompts(root, config.prompts.judge)
    judge_template = max(_tokens(t) for t in judge_prompts)
    judge_anchors = max(
        [_tokens(i.question + i.anchor_text()) for i in [*rubric.items.values(), rubric.sim_fidelity]]
        + [_tokens(a.instructions + a.check_text()) for a in rubric.audits.values()]
    )
    judge_out = config.max_tokens.judge
    for persona in personas:
        sim_system = _tokens(render_prompt(template, persona, turns, turns))  # longest at the last turn
        earlier, earlier_messages = 0, 0  # earlier sessions, which both sides see again in session 2
        notes_so_far = 0  # Mino's notes call sees every earlier note, across sessions
        for session in range(persona.sessions):
            between = _tokens(persona.between_sessions or "")
            history, messages = 0, 0
            for turn in range(1, turns + 1):
                if turn > 1:
                    sim.calls += 1
                    in_call = 1 + earlier_messages + messages  # system prompt + every message so far
                    note = (sim_note + between) if session else 0
                    sim.tokens_in += sim_system + note + earlier + history + MESSAGE_OVERHEAD * in_call
                    sim.tokens_out += sim_out
                user = _tokens(persona.opening[session]) if turn == 1 else sim_out
                history += user
                messages += 1
                agent.calls += 1
                in_call = 1 + earlier_messages + messages
                heading = agent_note if session else 0
                agent.tokens_in += agent_system + heading + earlier + history + MESSAGE_OVERHEAD * in_call
                agent.tokens_out += agent_out
                history += agent_out
                messages += 1
                if with_notes:  # a system and a user message: notes so far, then this exchange
                    notes.calls += 1
                    notes.tokens_in += notes_system + _tokens(NOTES_FRAMING) + notes_so_far + user + agent_out
                    notes.tokens_in += 2 * MESSAGE_OVERHEAD
                    notes.tokens_out += agent_out
                    notes_so_far += agent_out
            earlier += history
            earlier_messages += messages
        # judged once per conversation: one call per applicable item, plus the expected lines and fidelity
        transcript = earlier + MESSAGE_OVERHEAD * earlier_messages  # every message on its own numbered line
        first_try = judge_template + _tokens(persona_text(persona)) + transcript + judge_anchors
        # the retry sends back its own reply and the error (cut to ERROR_LIMIT characters)
        retry = first_try + judge_out + _tokens(RETRY) + math.ceil(ERROR_LIMIT / CHARS_PER_TOKEN)
        audits = len(rubric.audits_for(persona)) if judge_prompts.audit else 0  # §19 v23
        calls = len(rubric.applicable(persona)) + 2 + audits
        judge.calls += 2 * calls
        judge.tokens_in += calls * (first_try + retry)
        judge.tokens_out += calls * 2 * judge_out
    runs = config.run.runs_per_persona
    n = len(agent_names) * runs  # conversations per persona

    def scaled(est: RoleEstimate, k: int = n) -> RoleEstimate:
        return RoleEstimate(calls=est.calls * k, tokens_in=est.tokens_in * k, tokens_out=est.tokens_out * k)

    agents, mino_notes = scaled(agent), scaled(notes, runs)  # notes only in Mino's conversations
    agents = RoleEstimate(
        calls=agents.calls + mino_notes.calls,
        tokens_in=agents.tokens_in + mino_notes.tokens_in,
        tokens_out=agents.tokens_out + mino_notes.tokens_out,
    )
    return {"agent": agents, "user_sim": scaled(sim), "judge": scaled(judge)}


def dry_run_report(config: Config, root: Path, agent_names: list[str], personas: list[Persona]) -> str:
    estimates = estimate(config, root, agent_names, personas)
    runs = config.run.runs_per_persona
    sessions = sum(p.sessions for p in personas) * runs * len(agent_names)
    lines = [
        f"Dry run, no API calls: {len(agent_names)} agent(s) x {len(personas)} persona(s) x {runs} run(s) "
        f"= {len(agent_names) * len(personas) * runs} conversations, {sessions} sessions.",
        "",
        f"{'role':<10}{'calls':>8}{'tokens in':>14}{'tokens out':>14}{'cost (USD)':>14}",
    ]
    total = 0.0
    for role, est in estimates.items():
        cost = config.prices_usd_per_mtok[config.model_for(role)].cost(est.tokens_in, est.tokens_out)
        total += cost
        lines.append(f"{role:<10}{est.calls:>8}{est.tokens_in:>14}{est.tokens_out:>14}{cost:>14.4f}")
    lines += [
        "",
        f"Upper-bound cost: ${total:.6f}",
        "Assumes every session runs to max_turns with every message at max_tokens. Input text is counted",
        f"at 1 token per {CHARS_PER_TOKEN} characters plus {MESSAGE_OVERHEAD} per message, generous for English. A",
        "tokenizer that splits text more finely (other languages, code) can still exceed it. Every agent",
        "is estimated like the baseline: one call per turn. Judge calls, tokens and cost include one",
        "parse retry for every judge call.",
    ]
    if MINO in agent_names:
        lines += [
            "mino also makes a notes call after every reply (agent role): its guidance, every note so far",
            "(earlier sessions included) at max_tokens each, and the latest exchange.",
        ]
    estimated_models = {config.model_for(role) for role in estimates}
    zero = [m for m in config.zero_priced_models() if m in estimated_models]
    if zero:
        lines.append(f"Note: priced at 0, perhaps still placeholders: {', '.join(zero)}. Their cost shows as $0.")
    return "\n".join(lines)

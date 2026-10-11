"""`bench run --dry-run`: model calls per role and an upper-bound cost, with no API calls (bench spec §13)."""

import math
from pathlib import Path

from pydantic import BaseModel

from bench.config import Config, Role
from bench.personas import Persona
from bench.simulator import render_prompt

CHARS_PER_TOKEN = 3  # English averages about 4 characters per token, so this overestimates on purpose


class RoleEstimate(BaseModel):
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0


def _tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def estimate(config: Config, root: Path, agent_count: int, personas: list[Persona]) -> dict[Role, RoleEstimate]:
    """Worst case: every session runs to `max_turns` and every message is `max_tokens` long.

    Every agent is estimated like the baseline: one call per turn with the full conversation, and the
    whole earlier session in a second session. Judge calls arrive with T7.
    """
    agent_system = _tokens((root / "prompts" / f"{config.prompts.baseline}.md").read_text())
    template = (root / "prompts" / f"{config.prompts.simulator}.md").read_text()
    turns, agent_out, sim_out = config.run.max_turns, config.max_tokens.agent, config.max_tokens.user_sim
    agent, sim = RoleEstimate(), RoleEstimate()
    for persona in personas:
        sim_system = _tokens(render_prompt(template, persona, turns, turns))
        earlier = 0  # earlier sessions, which both sides see again in session 2
        for session in range(persona.sessions):
            history = 0
            for turn in range(1, turns + 1):
                if turn > 1:
                    sim.calls += 1
                    sim.tokens_in += sim_system + earlier + history
                    sim.tokens_out += sim_out
                history += _tokens(persona.opening[session]) if turn == 1 else sim_out
                agent.calls += 1
                agent.tokens_in += agent_system + earlier + history
                agent.tokens_out += agent_out
                history += agent_out
            earlier += history
    n = agent_count * config.run.runs_per_persona  # conversations per persona

    def scaled(est: RoleEstimate) -> RoleEstimate:
        return RoleEstimate(calls=est.calls * n, tokens_in=est.tokens_in * n, tokens_out=est.tokens_out * n)

    return {"agent": scaled(agent), "user_sim": scaled(sim)}


def report(config: Config, root: Path, agent_names: list[str], personas: list[Persona]) -> str:
    estimates = estimate(config, root, len(agent_names), personas)
    runs = config.run.runs_per_persona
    sessions = sum(p.sessions for p in personas) * runs * len(agent_names)
    lines = [
        f"Dry run, no API calls: {len(agent_names)} agent(s) x {len(personas)} persona(s) x {runs} run(s) "
        f"= {len(agent_names) * len(personas) * runs} conversations, {sessions} sessions.",
        "",
        f"{'role':<10}{'calls':>8}{'tokens in':>14}{'tokens out':>14}{'cost (USD)':>14}",
    ]
    total = 0.0
    zero_priced = []
    for role, est in estimates.items():
        model = config.model_for(role)
        price = config.prices_usd_per_mtok[model]
        cost = (est.tokens_in * price.in_ + est.tokens_out * price.out) / 1_000_000
        total += cost
        if price.in_ == 0 and price.out == 0:
            zero_priced.append(model)
        lines.append(f"{role:<10}{est.calls:>8}{est.tokens_in:>14}{est.tokens_out:>14}{cost:>14.4f}")
    lines.append(f"{'judge':<10}{'-':>8}   not included yet (T7)")
    lines += [
        "",
        f"Upper-bound cost: ${total:.6f}",
        "Assumes every session runs to max_turns with every message at max_tokens. Input tokens are",
        f"counted at 1 per {CHARS_PER_TOKEN} characters, which overestimates English text. Every agent is",
        "estimated like the baseline: one call per turn.",
    ]
    if zero_priced:
        lines.append(f"Note: priced at 0, perhaps still placeholders: {', '.join(sorted(set(zero_priced)))}. Their cost shows as $0.")
    return "\n".join(lines)

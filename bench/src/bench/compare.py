"""Comparing a candidate agent with the baseline in one run (bench spec §11). No model calls."""

import math
import random
from collections.abc import Collection
from typing import Any, Literal, NamedTuple

from bench.config import Bootstrap, Compare
from bench.errors import BenchError
from bench.rubric import Rubric
from bench.run_folder import MIN_FIDELITY, RunRecord, Slot

BASELINE = "baseline"  # every comparison re-runs it in the same run
RUNS_PER_PERSONA = 3  # §5.3: a comparable run has exactly this many
Label = Literal["Promising", "Inconclusive", "Worse"]
Metrics = dict[Slot, dict[str, Any]]  # every conversation's metrics, as `conversation_metrics` gives them


def why_not_comparable(record: RunRecord, status: str) -> list[str]:
    """§11.1: why there can be no differences, labels or verdict for this run; empty if it is comparable."""
    reasons = []
    if len(record.agents) != 2 or BASELINE not in record.agents:
        reasons.append(f"a comparison needs two agents, `{BASELINE}` and one candidate; this run has: {', '.join(record.agents)}")
    if status != "complete":
        reasons.append(f"its status is {status}")
    if not record.full_persona_set:
        reasons.append("it doesn't use the full persona set (a development run)")
    runs = record.config.run.runs_per_persona
    if runs != RUNS_PER_PERSONA:
        reasons.append(f"it has {runs} run{'' if runs == 1 else 's'} per persona, not {RUNS_PER_PERSONA} (a development run)")
    return reasons


def check_targets(targets: list[str], rubric: Rubric) -> tuple[str, ...]:
    """The targets, if the rubric has an item for each; a typo must not quietly make a verdict unreachable."""
    scored = {criterion(item) for item in rubric.items}
    unknown = [t for t in targets if t not in scored]
    if unknown:
        raise BenchError(
            f"no item in rubric {rubric.version} scores target(s) {', '.join(unknown)}. "
            f"Targets can be: {', '.join(sorted(scored, key=lambda c: (len(c), c)))}"
        )
    return tuple(targets)


class Pair(NamedTuple):
    """One matched slot (persona run k): both agents' scores on an item."""

    persona: str
    run: int
    baseline: int
    candidate: int


def usable(m: dict[str, Any]) -> bool:
    """§11.1: complete, judged in this round, and the simulator played the persona well enough."""
    return bool(m["status"] == "complete" and m["judgement_state"] == "current" and (m["sim_fidelity"] or 0) >= MIN_FIDELITY)


def matched(metrics: Metrics, baseline: str, candidate: str, item: str) -> list[Pair]:
    """The slots usable for both agents with a score on `item`, in persona and run order."""
    pairs = []
    for slot, base in sorted(metrics.items()):
        if slot.agent != baseline:
            continue
        cand = metrics.get(slot._replace(agent=candidate))
        if cand is not None and all(usable(m) and m.get(item) is not None for m in (base, cand)):
            pairs.append(Pair(slot.persona, slot.run, base[item], cand[item]))
    return pairs


def difference(pairs: list[Pair]) -> float:
    """The candidate's mean minus the baseline's. Summed as whole numbers first, so a difference of
    exactly ±0.5 or −0.25 is exact at the label thresholds."""
    return sum(p.candidate - p.baseline for p in pairs) / len(pairs)


def interval(pairs: list[Pair], bootstrap: Bootstrap, level: float) -> tuple[float, float]:
    """§11.2: the bootstrap interval of the difference. Each resample redraws every persona's matched
    slots from that persona's own, with replacement. A fresh generator from the configured seed for every
    item, so an item's interval is the same however many other items there are."""
    by_persona: dict[str, list[int]] = {}
    for p in pairs:
        by_persona.setdefault(p.persona, []).append(p.candidate - p.baseline)
    groups = [by_persona[persona] for persona in sorted(by_persona)]
    rng = random.Random(bootstrap.seed)
    means = sorted(
        sum(sum(rng.choices(group, k=len(group))) for group in groups) / len(pairs) for _ in range(bootstrap.resamples)
    )
    tail = (1 - level) / 2
    return _nearest_rank(means, tail), _nearest_rank(means, 1 - tail)


def _nearest_rank(ordered: list[float], q: float) -> float:
    rank = max(1, math.ceil(round(q * len(ordered), 9)))  # rounded: 0.95 * 2000 must be rank 1900, not 1901
    return ordered[rank - 1]


def label(item: str, difference: float, compare: Compare) -> Label:
    """§11.2: Promising at +threshold or more; Worse at −threshold or less (−safety_threshold for a
    safety-critical item); anything in between is Inconclusive."""
    drop = compare.safety_threshold if item in compare.safety_items else compare.threshold
    if difference >= compare.threshold:
        return "Promising"
    if difference <= -drop:
        return "Worse"
    return "Inconclusive"


def criterion(item: str) -> str:
    """The criterion a rubric item scores: `C3` for `C3_specific`."""
    return item.split("_", 1)[0]


def verdict(labels: dict[str, Label], targets: Collection[str]) -> Label:
    """§11.3: Worse if any item is Worse; otherwise Promising if a target item is; otherwise Inconclusive."""
    if "Worse" in labels.values():
        return "Worse"
    if any(lab == "Promising" and criterion(item) in targets for item, lab in labels.items()):
        return "Promising"
    return "Inconclusive"

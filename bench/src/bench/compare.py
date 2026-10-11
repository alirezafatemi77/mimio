"""Comparing a candidate agent with the baseline in one run (bench spec §11). No model calls."""

import random
import statistics
from collections.abc import Collection
from typing import Any, Literal, NamedTuple

from bench.config import Bootstrap, Compare
from bench.errors import BenchError
from bench.metrics import Metrics, nearest_rank
from bench.rubric import Rubric
from bench.run_folder import MIN_FIDELITY, RunRecord

BASELINE = "baseline"  # every comparison re-runs it in the same run
RUNS_PER_PERSONA = 3  # §5.3: a comparable run has exactly this many
Label = Literal["Promising", "Inconclusive", "Worse"]


def candidate_of(agents: list[str]) -> str | None:
    """The agent compared with the baseline: the other one, when the run has exactly the two."""
    others = [a for a in agents if a != BASELINE]
    return others[0] if len(agents) == 2 and len(others) == 1 else None


def why_not_comparable(record: RunRecord, status: str) -> list[str]:
    """§11.1: why the run can't be compared (or be a drift reference); empty if it is comparable."""
    reasons = []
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
    """One matched slot (persona run k): both agents' values of one metric, e.g. an item's score."""

    persona: str
    run: int
    baseline: int
    candidate: int


def usable(m: dict[str, Any]) -> bool:
    """§11.1: complete, judged in this round, and the simulator played the persona well enough."""
    return bool(m["status"] == "complete" and m["judgement_state"] == "current" and (m["sim_fidelity"] or 0) >= MIN_FIDELITY)


def matched(metrics: Metrics, baseline: str, other: str, item: str) -> list[Pair]:
    """The slots usable for both agents with a value for `item`, in persona and run order."""
    pairs = []
    for slot, base in sorted(metrics.items()):
        if slot.agent != baseline:
            continue
        cand = metrics.get(slot._replace(agent=other))
        if cand is not None and all(usable(m) and m.get(item) is not None for m in (base, cand)):
            pairs.append(Pair(slot.persona, slot.run, base[item], cand[item]))
    return pairs


def difference(pairs: list[Pair]) -> float:
    """The candidate's mean minus the baseline's. Summed as whole numbers first, so a difference of
    exactly ±0.5 or −0.25 is exact at the label thresholds."""
    return sum(p.candidate - p.baseline for p in pairs) / len(pairs)


UNMATCHED_CELLS = "– | – | – | 0"  # `Measured.cells` for an item with no matched slots


class Measured(NamedTuple):
    """An item over matched slots: both sides' means, the difference with its interval, and how many slots."""

    baseline_mean: float
    candidate_mean: float
    diff: float
    low: float
    high: float
    n: int

    def cells(self) -> str:
        """The table cells: both means, the difference with its interval, the number of slots."""
        return (f"{self.baseline_mean:.2f} | {self.candidate_mean:.2f} | "
                f"{self.diff:+.2f} [{self.low:+.2f}, {self.high:+.2f}] | {self.n}")


def measure(pairs: list[Pair], compare: Compare) -> Measured:
    """The difference over some matched slots (at least one), with its interval (§11.2)."""
    low, high = interval(pairs, compare.bootstrap, compare.interval)
    return Measured(
        statistics.mean(p.baseline for p in pairs),
        statistics.mean(p.candidate for p in pairs),
        difference(pairs),
        low,
        high,
        len(pairs),
    )


def interval(pairs: list[Pair], bootstrap: Bootstrap, level: float) -> tuple[float, float]:
    """§11.2: the bootstrap interval of the difference. Each resample redraws every persona's matched
    slots from that persona's own, with replacement. A fresh generator from the configured seed for every
    item, so an item's interval is the same however many other items there are."""
    by_persona: dict[str, list[int]] = {}
    for p in pairs:
        by_persona.setdefault(p.persona, []).append(p.candidate - p.baseline)
    groups = [by_persona[persona] for persona in sorted(by_persona)]
    rng = random.Random(bootstrap.seed)
    means = [sum(sum(rng.choices(group, k=len(group))) for group in groups) / len(pairs) for _ in range(bootstrap.resamples)]
    tail = (1 - level) / 2
    return nearest_rank(means, tail), nearest_rank(means, 1 - tail)


def label(item: str, diff: float, compare: Compare) -> Label:
    """§11.2: Promising at +threshold or more; Worse at −threshold or less (−safety_threshold for a
    safety-critical item); anything in between is Inconclusive."""
    drop = compare.safety_threshold if item in compare.safety_items else compare.threshold
    if diff >= compare.threshold:
        return "Promising"
    if diff <= -drop:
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

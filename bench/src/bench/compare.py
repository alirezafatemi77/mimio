"""Comparing a candidate agent with the baseline in one run (bench spec §11). No model calls."""

import random
import statistics
from collections.abc import Collection
from typing import Any, Literal, NamedTuple

from bench.config import Bootstrap, Compare
from bench.errors import BenchError
from bench.metrics import Metrics, nearest_rank
from bench.rubric import Rubric, coverage_key
from bench.run_folder import MIN_FIDELITY, RunRecord, Slot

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
    baseline: float  # a whole number for an item's score; a derived score (§19 v23) has decimals
    candidate: float


NOT_REACHED = "challenge not reached"
COVERAGE = "coverage"  # the reason's start for a conversation that didn't test an item: "coverage limited"


def why_unusable(m: dict[str, Any], item: str | None = None, coverage: bool = True) -> str | None:
    """§11.1: why a conversation can't be used (for `item`, if given: its score must be present), or None.
    A usable one is complete, judged in this round, and its simulator played the persona well enough.
    For an item whose coverage was recorded, it must also have tested the item (§19 v21), unless
    `coverage` is False: then a limited or untested conversation counts as usable."""
    if m["status"] != "complete":
        return str(m["status"]).replace("_", " ")
    if m["judgement_state"] != "current":
        return "unjudged" if m["judgement_state"] == "none" else "awaiting re-judging"
    if m["sim_fidelity"] is None:
        return "sim_fidelity missing"
    if m["sim_fidelity"] < MIN_FIDELITY:
        return f"low sim_fidelity ({m['sim_fidelity']})"
    if item is not None and m.get(item) is None:
        return f"missing {item}"
    if item is not None and item in m.get("untested", ()):
        return NOT_REACHED  # its challenge didn't happen, so it isn't evidence for this item (§19 v20)
    if item is not None and coverage and m.get(coverage_key(item)) not in (None, "tested"):
        return f"{COVERAGE} {m[coverage_key(item)]}"  # it didn't test the item: counted apart (§19 v21)
    return None


def usable(m: dict[str, Any]) -> bool:
    return why_unusable(m) is None


def matched(metrics: Metrics, baseline: str, other: str, item: str) -> list[Pair]:
    """The slots usable for both agents with a value for `item`, in persona and run order."""
    pairs = []
    for slot, base in sorted(metrics.items()):
        if slot.agent != baseline:
            continue
        cand = metrics.get(slot._replace(agent=other))
        if cand is not None and why_unusable(base, item) is None and why_unusable(cand, item) is None:
            pairs.append(Pair(slot.persona, slot.run, base[item], cand[item]))
    return pairs


class Unmatched(NamedTuple):
    """A slot left out of some items for both sides, and why: each side's reason."""

    persona: str
    run: int
    items: list[str]
    every_item: bool
    why: str


def unmatched(
    metrics: Metrics, sides: dict[str, str], applicable: dict[str, list[str]], runs: int
) -> list[Unmatched]:
    """Every slot left out of an applicable item, in persona and run order. `sides` names the two agents'
    keys in `metrics` for the reader, e.g. {"baseline": "baseline", "echo": "echo"}."""
    out = []
    for persona in sorted(applicable):
        items = applicable[persona]
        for k in range(1, runs + 1):
            ms = {name: metrics.get(Slot(agent, persona, k)) for agent, name in sides.items()}
            left = [i for i in items if any(m is None or why_unusable(m, i) for m in ms.values())]
            if not left:
                continue
            why = []
            for name, m in ms.items():
                if m is None:
                    why.append(f"{name}: not in the run")
                    continue
                reason = why_unusable(m)
                each = {i: why_unusable(m, i) for i in left}
                groups: dict[str, list[str]] = {}  # each reason and its items: not reached, coverage, missing
                for i in left:
                    why_item = each[i]
                    if why_item is not None:
                        groups.setdefault("missing" if why_item.startswith("missing ") else why_item, []).append(i)
                order = sorted(groups, key=lambda r: (r != NOT_REACHED, r == "missing", r))
                parts = ["missing " + ", ".join(groups[r]) if r == "missing" else f"{r} ({', '.join(groups[r])})" for r in order]
                if reason or parts:
                    why.append(f"{name}: {reason or ' and '.join(parts)}")
            out.append(Unmatched(persona, k, left, left == items, "; ".join(why)))
    return out


def difference(pairs: list[Pair]) -> float:
    """The candidate's mean minus the baseline's. Summed as whole numbers first, so a difference of
    exactly ±0.5 or −0.25 is exact at the label thresholds."""
    return sum(p.candidate - p.baseline for p in pairs) / len(pairs)


def unmatched_lines(slots: list[Unmatched]) -> list[str]:
    """The report's list of unmatched slots (§11.1)."""
    if not slots:
        return ["Unmatched slots: none.", ""]
    rows = [f"| {u.persona} | {u.run} | {'every item' if u.every_item else ', '.join(u.items)} | {u.why} |" for u in slots]
    return ["### Unmatched slots", "", "Left out for both sides.", "", "| Persona | Run | Left out of | Why |", "|---|---|---|---|", *rows, ""]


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
    by_persona: dict[str, list[float]] = {}
    for p in pairs:
        by_persona.setdefault(p.persona, []).append(p.candidate - p.baseline)
    groups = [by_persona[persona] for persona in sorted(by_persona)]
    rng = random.Random(bootstrap.seed)
    means = [sum(sum(rng.choices(group, k=len(group))) for group in groups) / len(pairs) for _ in range(bootstrap.resamples)]
    tail = (1 - level) / 2
    return nearest_rank(means, tail), nearest_rank(means, 1 - tail)


def too_few_tested(pairs: list[Pair], compare: Compare) -> str | None:
    """§19 v21: why an item that records coverage has too few matched tested slots to be Promising, or None."""
    personas = len({p.persona for p in pairs})
    if len(pairs) >= compare.min_tested_slots and personas >= compare.min_tested_personas:
        return None
    return (f"too few tested slots: {len(pairs)} from {personas} persona{'' if personas == 1 else 's'}; "
            f"needs {compare.min_tested_slots} from {compare.min_tested_personas}")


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

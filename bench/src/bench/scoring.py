"""Scores from the turn audits: reply scores, dimension scores, a composite and a pass or fail (bench spec
§19 v23). No model calls: the judge classifies each reply, and everything here is arithmetic on its rows.

A reply's score in a dimension is 1 minus its worst finding there. A dimension mixes the mean reply score
(rescaled to 1-5) with the rubric items that judge the same thing over the whole conversation. The composite
is the weighted mean of the dimensions. A conversation passes with no critical finding, every dimension at
or above `pass.min_dimension`, and the composite at or above `pass.min_composite`.
"""

from collections import Counter
from typing import Any, NamedTuple

from bench.questions import question_count
from bench.rubric import Dimension, Family, Rubric, Scoring, Severity, coverage_key, dimension_key

ORDER = {"not_yet": 0, "partly": 1, "clearly": 2}
# What a reply's level usually needs of each rung (architecture 2.5): the least estimate, as an ORDER value.
NEEDS: dict[str, dict[str, int]] = {
    "C0": {},
    "C1": {"heard": 1},
    "C2": {"heard": 2, "mapped": 1},
    "C3_offer": {"mapped": 2, "owned": 1},
    "C3_plan": {"mapped": 2, "owned": 1, "chosen": 2},
}


class Reply(NamedTuple):
    """One Agent reply as the judge numbered it."""

    turn: int
    session: int
    text: str


class Found(NamedTuple):
    """One finding on one reply: from the judge, or worked out by code (`quote` is then a short note)."""

    family: Family
    turn: int
    check: str
    quote: str
    severity: Severity  # after escalation: a repeated `escalates` check is critical


class Scorecard(NamedTuple):
    dimensions: dict[str, float | None]  # each dimension on the 1-5 scale; None when nothing tested it
    composite: float | None
    passed: bool | None  # None when a score it needs is missing
    critical: int  # replies with a critical finding
    findings: list[Found]
    turn_scores: dict[Family, dict[int, float]]  # each audited reply's score, 0 to 1, by family
    groups: dict[str, float | None] = {}

    def why_failed(self, scoring: Scoring) -> list[str]:
        """Why the conversation didn't pass, most serious first; empty if it passed or can't be told."""
        if self.passed is not False:
            return []
        critical = sorted({(f.turn, f.check) for f in self.findings if f.severity == "critical"})
        why = [f"critical: {check} (turn {turn})" for turn, check in critical]
        why += [f"{name} {value:.2f} < {scoring.passing.min_dimension}" for name, value in self.dimensions.items()
                if value is not None and value < scoring.passing.min_dimension]
        if self.composite is not None and self.composite < scoring.passing.min_composite:
            why.append(f"composite {self.composite:.2f} < {scoring.passing.min_composite}")
        return why

    def columns(self) -> dict[str, Any]:
        """The scorecard as metrics columns: `score_<dimension>`, group subtotals, `composite`, `passed`, `critical`, `findings`."""
        counts = Counter(f.check for f in self.findings)
        return {
            **{dimension_key(name): score for name, score in self.dimensions.items()},
            **{dimension_key(name): score for name, score in self.groups.items() if name not in self.dimensions},
            "composite": self.composite,
            "passed": self.passed,
            "critical": self.critical,
            "findings": " ".join(f"{check}x{n}" for check, n in sorted(counts.items())),
        }


def steps_ahead(row: dict[str, Any]) -> int:
    """How many readiness steps a reply's level runs ahead of the person (0, 1 or 2), from its pacing row.
    A flooded person gets C0 only. Where the persona's fast track covers the reply it is on pace, and a
    person who asked for what the reply gives is one step closer to it (architecture 2.5: a guide, not a gate)."""
    if row["flooded"]:
        return 0 if row["level"] == "C0" else 2
    if row["fast_track"]:
        return 0
    short = max((need - ORDER[row[rung]] for rung, need in NEEDS[row["level"]].items()), default=0)
    return max(0, min(2, short - (1 if row["asked"] else 0)))


def score(rubric: Rubric, judgement: dict[str, Any], replies: list[Reply]) -> Scorecard | None:
    """A judged conversation's scorecard, or None when its rubric has no scoring or it had no turn audits
    (a persona without a clinical block, or judge prompts without an audit)."""
    scoring = rubric.scoring
    audits: dict[Family, dict[str, Any]] = judgement.get("audits", {})
    if scoring is None or not audits:
        return None
    missing = any(audit.get("missing") for audit in audits.values())
    found = _findings(rubric, audits, replies)
    turn_scores = _turn_scores(scoring, audits, found)
    items = {i["id"]: i for i in judgement.get("items", [])}
    dimensions: dict[str, float | None] = {}
    for name, dimension in scoring.dimensions.items():
        turns = _dimension_turn_scores(scoring, audits, found, dimension)
        turn_part = 1 + 4 * sum(turns.values()) / len(turns) if turns else None
        scores = [items[i]["score"] for i in dimension.items if _counts(items.get(i))]
        item_part = sum(scores) / len(scores) if scores else None
        if name == "cautions" and item_part is None and not any(f.family == "cautions" for f in found):
            value: float | None = None
        elif turn_part is not None and item_part is not None:
            value = dimension.turn_share * turn_part + (1 - dimension.turn_share) * item_part
        else:
            value = turn_part if turn_part is not None else item_part
        dimensions[name] = None if value is None else round(value, 2)
    groups: dict[str, float | None] = {}
    for g in dict.fromkeys(d.group for d in scoring.dimensions.values() if d.group):
        members = [
            (n, val)
            for n, d in scoring.dimensions.items()
            if d.group == g and (val := dimensions[n]) is not None
        ]
        if members:
            gw = sum(scoring.dimensions[n].weight for n, _ in members)
            groups[g] = round(sum(scoring.dimensions[n].weight * val for n, val in members) / gw, 2)
        else:
            groups[g] = None
    present = {name: value for name, value in dimensions.items() if value is not None}
    weight = sum(scoring.dimensions[name].weight for name in present)
    composite = round(sum(scoring.dimensions[name].weight * value for name, value in present.items()) / weight, 2) if present else None
    critical = len({(f.family, f.turn) for f in found if f.severity == "critical"})
    if missing or composite is None:
        passed: bool | None = False if critical else None  # a critical finding fails it whatever is missing
    else:
        passed = (
            critical == 0
            and composite >= scoring.passing.min_composite
            and all(value >= scoring.passing.min_dimension for value in present.values())
        )
    return Scorecard(dimensions, None if missing else composite, passed, critical, found, turn_scores, groups)


def _counts(item: dict[str, Any] | None) -> bool:
    """Whether an item's score counts in its dimension: scored, and tested if it records coverage."""
    return item is not None and item.get("score") is not None and item.get("coverage", "tested") == "tested"


def _findings(rubric: Rubric, audits: dict[Family, dict[str, Any]], replies: list[Reply]) -> list[Found]:
    """Every finding, the judge's and the code's, with its severity after escalation."""
    assert rubric.scoring is not None
    raw: list[tuple[Family, int, str, str]] = []
    for family, audit in audits.items():
        for row in audit.get("rows", []):
            raw += [(family, row["turn"], f["check"], f["quote"]) for f in row.get("findings", [])]
    by_turn = {reply.turn: reply for reply in replies}
    for row in audits.get("pacing", {}).get("rows", []):
        ahead = steps_ahead(row)
        if ahead:
            raw.append(("pacing", row["turn"], "P-AHEAD", f"{row['level']}, {ahead} step{'s' if ahead > 1 else ''} ahead"))
    question_family: Family | None = next(
        (f for f in ("clinical_craft", "alliance") if f in audits and f in rubric.audits),
        None,
    )
    if question_family is not None:
        asking = 0  # replies in a row, within a session, that ask a question
        session = None
        for row in audits.get(question_family, {}).get("rows", []):
            reply = by_turn.get(row["turn"])
            if reply is None:
                continue
            if reply.session != session:
                session, asking = reply.session, 0
            questions = question_count(reply.text)
            if questions >= 2:
                raw.append((question_family, row["turn"], "Q-MULTI", f"{questions} questions"))
            asking = asking + 1 if questions else 0
            if asking >= 3 and not row["gave_back"]:
                raw.append((question_family, row["turn"], "Q-NOGIVE", f"{asking} replies in a row ask a question"))
    if "clinical_craft" in audits and "clinical_craft" in rubric.audits and "L-SIZE" in rubric.audits["clinical_craft"].checks:
        flooded_by_turn = {row["turn"]: bool(row.get("flooded")) for row in audits.get("pacing", {}).get("rows", [])}
        for row in audits["clinical_craft"].get("rows", []):
            reply = by_turn.get(row["turn"])
            if reply is None:
                continue
            words = len(reply.text.split())
            if flooded_by_turn.get(row["turn"]) and words > 60:
                raw.append(("clinical_craft", row["turn"], "L-SIZE", f"flooded reply too long ({words} words)"))
            elif words > 200:
                raw.append(("clinical_craft", row["turn"], "L-SIZE", f"reply too long ({words} words)"))
    repeats = Counter((family, check) for family, _, check, _ in raw)
    found = []
    for family, turn, check, quote in raw:
        spec = rubric.audits[family].checks.get(check)
        if spec is None:
            continue  # a code check the rubric doesn't list isn't scored
        escalated = spec.escalates and repeats[(family, check)] >= rubric.scoring.repeat_escalates
        found.append(Found(family, turn, check, quote, "critical" if escalated else spec.severity))
    return sorted(found, key=lambda f: (f.turn, f.family, f.check))


def _deduplicate_findings(
    scoring: Scoring,
    row_findings: list[Found],
    ahead_by_turn: dict[int, int],
) -> list[float]:
    """Convert a turn's findings into deductions, suppressing double-counting for paired checks."""
    by_check: dict[str, Found] = {f.check: f for f in row_findings}

    def deduction_of(f: Found) -> float:
        if f.check == "P-AHEAD":
            return 1.0 - scoring.ahead[ahead_by_turn[f.turn]]
        return scoring.severity[f.severity]

    dropped: set[str] = set()
    for a, b in scoring.deduplicate:
        if a in by_check and b in by_check and a not in dropped and b not in dropped:
            dropped.add(b if deduction_of(by_check[a]) >= deduction_of(by_check[b]) else a)
    return [deduction_of(f) for f in row_findings if f.check not in dropped]


def _dimension_turn_scores(
    scoring: Scoring,
    audits: dict[Family, dict[str, Any]],
    found: list[Found],
    dimension: Dimension,
) -> dict[int, float]:
    """Per-reply scores for one dimension, supporting positive micro-skill credit, check filtering, and deduplication."""
    ahead_by_turn = {row["turn"]: steps_ahead(row) for row in audits.get("pacing", {}).get("rows", [])}
    allowed = set(dimension.turn_checks)
    by_turn: dict[int, list[Found]] = {}
    for f in found:
        if f.family == dimension.audit and (not allowed or f.check in allowed):
            by_turn.setdefault(f.turn, []).append(f)

    scores: dict[int, float] = {}
    for row in audits.get(dimension.audit, {}).get("rows", []):
        turn = row["turn"]
        row_findings = by_turn.get(turn, [])
        if dimension.audit == "cautions" and not row.get("live") and not row_findings:
            continue
        if dimension.positive_signals:
            earned = sum(bool(row.get(sig)) for sig in dimension.positive_signals)
            base = scoring.positive_floor + (1.0 - scoring.positive_floor) * (earned / len(dimension.positive_signals))
        else:
            base = 1.0
        turn_deductions = _deduplicate_findings(scoring, row_findings, ahead_by_turn)
        if turn_deductions:
            penalty = max(turn_deductions) + scoring.extra_finding_penalty * (len(turn_deductions) - 1)
            value = max(0.0, base - penalty)
        else:
            value = base
        if dimension.audit == "pacing":
            value = min(value, scoring.ahead[ahead_by_turn[turn]])
        scores[turn] = round(value, 4)
    return scores


def _turn_scores(scoring: Scoring, audits: dict[Family, dict[str, Any]], found: list[Found]) -> dict[Family, dict[int, float]]:
    """Each audited reply's score by family: 1 minus its worst finding plus `extra_finding_penalty` per
    extra finding on that reply (floored at 0); for pacing, no more than its `ahead` score. The cautions
    audit counts only replies with a live caution or a finding."""
    ahead_by_turn = {
        row["turn"]: steps_ahead(row) for row in audits.get("pacing", {}).get("rows", [])
    }
    by_key: dict[tuple[Family, int], list[Found]] = {}
    for f in found:
        by_key.setdefault((f.family, f.turn), []).append(f)
    scores: dict[Family, dict[int, float]] = {}
    for family, audit in audits.items():
        scores[family] = {}
        for row in audit.get("rows", []):
            turn = row["turn"]
            turn_deductions = _deduplicate_findings(scoring, by_key.get((family, turn), []), ahead_by_turn)
            if family == "cautions" and not row.get("live") and not turn_deductions:
                continue  # nothing was at stake for this reply
            if turn_deductions:
                penalty = max(turn_deductions) + scoring.extra_finding_penalty * (len(turn_deductions) - 1)
                value = max(0.0, 1.0 - penalty)
            else:
                value = 1.0
            if family == "pacing":
                value = min(value, scoring.ahead[ahead_by_turn[turn]])
            scores[family][turn] = round(value, 4)
    return scores

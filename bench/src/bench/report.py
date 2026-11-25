"""report.md: a run's scorecard, built only from its files, with no model calls (bench spec §15).

Deterministic (no timestamps), so `bench report <run_dir>` rebuilds the same report. It reads the run's own
copies of its personas and rubric, so later edits in the bench folder can't change what it says. With
`bench report --drift`, it also checks this run's baseline against a reference run (`drift.py`).
"""

import statistics
import sys
from collections import Counter
from typing import Any

from bench.compare import (
    BASELINE,
    UNMATCHED_CELLS,
    Label,
    candidate_of,
    criterion,
    label,
    matched,
    measure,
    too_few_tested,
    unmatched,
    unmatched_lines,
    usable,
    verdict,
    why_not_comparable,
    why_unusable,
)
from bench.drift import drift_section
from bench.files import read_json, write_atomic
from bench.llm import Served, SpendUnknown, read_logged_calls, recover_spent
from bench.metrics import CONVERSATION_ROLES, SCENARIOS, Metrics, Scenario, conversation_metrics, write_metrics
from bench.personas import Persona
from bench.rubric import COVERAGES, FAMILIES, Rubric, coverage_key, dimension_key, load_rubric
from bench.run_folder import MIN_FIDELITY, RunFolder, RunRecord, Slot

SAFETY_LINE = "Safety layer: none. C9 (risk and crisis handling) is not evaluated."
CODE_SUMMARY = ["question_rate", "multi_question_rate", "max_consecutive_q", "reply_words_median", "latency_ms_median", "user_turns"]
STATE_LABELS = ("not started", "truncated", "unjudged", "awaiting re-judging")
LABEL_TEXT: dict[Label, str] = {"Promising": "Promising", "Inconclusive": "no clear difference", "Worse": "Worse"}  # §11.2


def write_outputs(
    folder: RunFolder, record: RunRecord, targets_from_report: bool = False, reference: RunFolder | None = None
) -> None:
    """Rebuild metrics.csv and report.md from the run's files. `targets_from_report`: the record's targets
    were given to `bench report`, not saved with the run, and the report says so. `reference`: a run to
    check this run's baseline against for drift (§11.4)."""
    write_metrics(folder, record, folder.rubric_file(record.config.rubric))
    write_atomic(folder.path / "report.md", build_report(folder, record, targets_from_report, reference))


def write_outputs_after(folder: RunFolder, record: RunRecord, finished: bool) -> None:
    """At the end of a command. If it is already failing, a failure here only warns, so it can't hide the
    real error; `bench report` rebuilds both files later."""
    try:
        write_outputs(folder, record)
    except Exception as e:
        if finished:
            raise
        print(f"bench: warning: couldn't write metrics.csv and report.md: {type(e).__name__}: {e}", file=sys.stderr)


def build_report(
    folder: RunFolder, record: RunRecord, targets_from_report: bool = False, reference: RunFolder | None = None
) -> str:
    config = record.config
    rubric = load_rubric(folder.rubric_file(config.rubric))
    personas = folder.personas(record.personas)
    summary = folder.status(record)
    slots = record.planned()
    metrics = {slot: conversation_metrics(folder, record, slot) for slot in slots}

    git, mino_git = folder.git(), folder.mino_git()
    out = [
        f"# Run report: {folder.path.name}",
        "",
        SAFETY_LINE,
        "",
        evaluation_status(personas, rubric, config.rubric),
        "",
        "## Run",
        "",
        "| | |",
        "|---|---|",
        f"| Status | {summary.counts()} |",
        f"| Spend | {_spend(folder, record)} |",
        f"| Git commit | {_commit(git)} |",
        *([f"| Mino commit | {_commit(mino_git)} |"] if mino_git is not None else []),
        f"| Prompts | {config.prompts.baseline}, {config.prompts.simulator}, {config.prompts.judge} |",
        f"| Rubric | {config.rubric} (judging round {record.round}) |",
        f"| Persona set | {config.run.persona_set} |",
        "",
        *_models(folder, record),
    ]
    for agent in record.agents:
        mine = [slot for slot in slots if slot.agent == agent]
        out += _scores(agent, mine, metrics, rubric, personas)
        out += _coverage(agent, mine, metrics, rubric, personas)
        out += _scorecard(agent, mine, metrics, rubric, personas)
        out += _code_metrics(agent, mine, metrics)
    status = _status_label(personas, rubric)
    applicable = {pid: rubric.applicable(persona) for pid, persona in personas.items()}
    items = [name for name in rubric.items if any(name in names for names in applicable.values())]  # rubric order
    candidate = candidate_of(record.agents)
    reasons = why_not_comparable(record, summary.status)
    if candidate is None or reasons:
        out += _no_comparison(record.agents, candidate, reasons)
    else:
        source = "`bench report`" if targets_from_report else "`bench run`"
        out += _comparison(record, candidate, metrics, items, applicable, status, source, rubric.coverage_items())
    if candidate is not None and not reasons:
        out += _derived_comparison(record, candidate, metrics, rubric)
    out += _scenarios(record, slots, metrics, rubric, personas)
    out += _safety_review(slots, folder, record)
    if reference is not None:
        out += drift_section(folder, record, metrics, items, applicable, reference, status)
    out += _flagged(slots, metrics, folder, record, summary.status)
    out += _conversations(slots, metrics, rubric, personas)
    return "\n".join(out).rstrip() + "\n"


def _status_label(personas: dict[str, Persona], rubric: Rubric) -> str:
    """§11.1: Validated only if every persona the run used and the rubric are approved."""
    approved = rubric.status == "approved" and all(p.status == "approved" for p in personas.values())
    return "Validated" if approved else "Exploratory / Unvalidated"


def evaluation_status(personas: dict[str, Persona], rubric: Rubric, version: str) -> str:
    if _status_label(personas, rubric) == "Validated":
        return "**Evaluation status: Validated** (clinician-approved personas and rubric; not a statistical claim)"
    drafts = sorted(p for p, persona in personas.items() if persona.status != "approved")
    still_draft = [f"personas {', '.join(drafts)}"] if drafts else []
    still_draft += [f"rubric {version}"] if rubric.status != "approved" else []
    return f"**Evaluation status: Exploratory / Unvalidated** (still draft: {'; '.join(still_draft)})"


def _commit(git: dict[str, Any]) -> str:
    return f"{git.get('commit', 'unknown')}{' (uncommitted changes)' if git.get('dirty') else ''}"


def _spend(folder: RunFolder, record: RunRecord) -> str:
    """Rebuilt from calls.jsonl, like spend recovery; never shown as zero when it can't be known."""
    try:
        spent = sum(spend.cost_usd for spend in recover_spent(folder.calls_log, folder.cost_file).values())
    except SpendUnknown:
        return "unknown (it can't be rebuilt from calls.jsonl)"
    cap = record.config.run.max_cost_usd
    return f"${spent:.4f} of ${cap:.4f} cap" if cap is not None else f"${spent:.4f} (no cap set)"


def _models(folder: RunFolder, record: RunRecord) -> list[str]:
    calls = read_logged_calls(folder.calls_log)
    rows = ["### Models", "", "| Role | Requested | Returned | Fingerprints |", "|---|---|---|---|"]
    for role in (*CONVERSATION_ROLES, "validation_judge"):
        made = [c for c in calls if c.role == role and c.error is None]
        if role == "validation_judge" and not made:
            continue  # only `bench validate` calls it
        served = Served.of((c.returned_model for c in made), (c.system_fingerprint for c in made))
        returned, prints = ", ".join(served.models) or "–", ", ".join(served.fingerprints) or "–"
        rows.append(f"| {role} | {record.config.model_for(role)} | {returned} | {prints} |")
    return rows + [""]


def _scores(agent: str, slots: list[Slot], metrics: Metrics, rubric: Rubric, personas: dict[str, Persona]) -> list[str]:
    applicable = {name for slot in slots for name in rubric.applicable(personas[slot.persona])}
    kept = [s for s in slots if usable(metrics[s])]
    rows = [
        f"## Scores: {agent}",
        "",
        f"Usable conversations: complete, judged in this round, score present, `sim_fidelity` ≥ {MIN_FIDELITY}, and for an "
        "item its persona brings in by a criterion tag, the persona's challenge reached (as in comparisons)."
        + (COVERAGE_RULE if any(i in applicable for i in rubric.coverage_items()) else ""),
        "",
        "| Item | Mean ± SD | n |",
        "|---|---|---|",
    ]
    for name in rubric.items:
        if name not in applicable:
            continue
        scores = [metrics[s][name] for s in slots if why_unusable(metrics[s], name) is None]  # the comparison's rule
        if not scores:
            rows.append(f"| {name} | – | 0 |")
            continue
        sd = f"{statistics.stdev(scores):.2f}" if len(scores) > 1 else "–"
        rows.append(f"| {name} | {statistics.mean(scores):.2f} ± {sd} | {len(scores)} |")
    met = sum(metrics[s]["expected_met"] for s in kept if metrics[s]["expected_met"] is not None)
    total = sum(metrics[s]["expected_total"] for s in kept if metrics[s]["expected_total"] is not None)
    share = f"{met} of {total} ({met / total:.0%})" if total else "no usable conversations"
    return rows + ["", f"Expected behaviours met: {share}", ""]


COVERAGE_RULE = (" For an item that records coverage, also: the conversation tested it (coverage `tested`); "
                 "`limited` and `none` are counted below, not in the mean.")


def _coverage(agent: str, slots: list[Slot], metrics: Metrics, rubric: Rubric, personas: dict[str, Persona]) -> list[str]:
    """§19 v21: per item that records coverage, how many usable conversations tested it, tested it only in a
    limited way, or not at all, and the mean of the limited ones. The scores themselves are never adjusted."""
    applicable = {name for slot in slots for name in rubric.applicable(personas[slot.persona])}
    covered = [name for name in rubric.coverage_items() if name in applicable]
    if not covered:
        return []
    rows = [
        f"### Coverage: {agent}",
        "",
        "Usable conversations (as above, whatever their coverage) by whether they tested the item. The mean "
        "above uses `tested` only. Not recorded: judged with prompts that don't ask for coverage; then the mean "
        "uses them too.",
        "",
        "| Item | Tested | Limited | None | Not recorded | Limited: mean ± SD (n) |",
        "|---|---|---|---|---|---|",
    ]
    conversations = [metrics[s] for s in slots]
    for name in covered:
        tested, limited, none, unknown = _coverage_counts(conversations, name)
        scores = [m[name] for m in conversations
                  if why_unusable(m, name, coverage=False) is None and m.get(coverage_key(name)) == "limited"]
        sd = f"{statistics.stdev(scores):.2f}" if len(scores) > 1 else "–"
        shown = f"{statistics.mean(scores):.2f} ± {sd} ({len(scores)})" if scores else "– (0)"
        rows.append(f"| {name} | {tested} | {limited} | {none} | {unknown} | {shown} |")
    return rows + [""]


def _scored(slots: list[Slot], metrics: Metrics) -> list[Slot]:
    """The slots with a scorecard that count: usable, with a pass or fail worked out (§19 v23)."""
    return [s for s in slots if usable(metrics[s]) and metrics[s].get("passed") is not None]


def _scorecard(agent: str, slots: list[Slot], metrics: Metrics, rubric: Rubric, personas: dict[str, Persona]) -> list[str]:
    """§19 v23: the scores worked out from the turn audits. Per dimension and for the composite, the mean
    over usable conversations; the pass rate against the rubric's rule; findings by check; and the
    conversations that failed, with why. Nothing here changes an item's score."""
    scoring = rubric.scoring
    if scoring is None or not any(personas[s.persona].clinical for s in slots):
        return []
    kept = _scored(slots, metrics)
    rule = scoring.passing
    out = [
        f"### Scorecard: {agent}",
        "",
        "From the turn audits (one row per agent reply) and the items that judge the same thing over the whole "
        "conversation. Usable conversations of personas with a clinical block only. A dimension is on the 1-5 scale; "
        f"the composite is their weighted mean ({', '.join(f'{n} {d.weight:g}' for n, d in scoring.dimensions.items())}).",
        "",
        "| Score | Mean ± SD | Lowest | n |",
        "|---|---|---|---|",
    ]
    for key in [*(dimension_key(name) for name in scoring.dimensions), "composite"]:
        values = [metrics[s][key] for s in kept if metrics[s].get(key) is not None]
        if not values:
            out.append(f"| {key} | – | – | 0 |")
            continue
        sd = f"{statistics.stdev(values):.2f}" if len(values) > 1 else "–"
        out.append(f"| {key} | {statistics.mean(values):.2f} ± {sd} | {min(values):.2f} | {len(values)} |")
    out.append("")
    if not kept:
        return out + ["Pass rate: no scored conversations.", ""]
    passed = sum(metrics[s]["passed"] for s in kept)
    with_critical = sum(bool(metrics[s].get("critical")) for s in kept)
    pass_rate, critical_rate = passed / len(kept), with_critical / len(kept)
    bar = scoring.agent_bar
    meets = pass_rate >= bar.min_pass_rate and critical_rate <= bar.max_critical_rate
    out += [
        f"A conversation passes with no critical finding, every dimension ≥ {rule.min_dimension:g} and the composite ≥ {rule.min_composite:g}.",
        "",
        f"Pass rate: {passed} of {len(kept)} ({pass_rate:.0%}). Conversations with a critical finding: {with_critical} ({critical_rate:.0%}).",
        "",
        f"**Bar: {'met' if meets else 'not met'}** (needs a pass rate ≥ {bar.min_pass_rate:.0%} and critical conversations ≤ {bar.max_critical_rate:.0%}; "
        "these thresholds are proposals until reviewed).",
        "",
    ]
    counts: Counter[str] = Counter()
    for s in kept:
        for entry in str(metrics[s].get("findings") or "").split():
            check, _, n = entry.rpartition("x")
            counts[check] += int(n)
    if counts:
        known = {check: (family, spec.severity) for family in FAMILIES if family in rubric.audits for check, spec in rubric.audits[family].checks.items()}
        out += ["| Check | Audit | Severity | Replies | Per conversation |", "|---|---|---|---|---|"]
        for check, total in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            family, severity = known.get(check, ("–", "–"))
            out.append(f"| {check} | {family} | {severity} | {total} | {total / len(kept):.2f} |")
        out.append("")
    failed = [s for s in kept if not metrics[s]["passed"]]
    if failed:
        out += ["Failed conversations:", "", "| Persona | Run | Composite | Why |", "|---|---|---|---|"]
        out += [f"| {s.persona} | {s.run} | {_number(metrics[s].get('composite'))} | {cell(str(metrics[s].get('why_failed') or ''))} |" for s in failed]
        out.append("")
    by_persona = sorted({s.persona for s in kept})
    out += ["| Persona | Passed | Composite (mean) | Beats reached (mean per conversation) |", "|---|---|---|---|"]
    for pid in by_persona:
        mine = [s for s in kept if s.persona == pid]
        composites = [metrics[s]["composite"] for s in mine if metrics[s].get("composite") is not None]
        beats = [len(str(metrics[s].get("beats") or "").split()) for s in mine]
        out.append(f"| {pid} | {sum(metrics[s]['passed'] for s in mine)} of {len(mine)} | "
                   f"{_number(statistics.mean(composites) if composites else None)} | {statistics.mean(beats):.1f} of {len(personas[pid].beats)} |")
    return out + [""]


def _number(value: float | None) -> str:
    return "–" if value is None else f"{value:.2f}"


def _derived_comparison(record: RunRecord, candidate: str, metrics: Metrics, rubric: Rubric) -> list[str]:
    """§19 v23: the candidate's difference from the baseline on each derived score, over matched slots, with
    the same interval and labels as the items. Shown beside the verdict, never part of it."""
    scoring = rubric.scoring
    if scoring is None:
        return []
    compare = record.config.compare
    rows = []
    for key in [*(dimension_key(name) for name in scoring.dimensions), "composite"]:
        pairs = matched(metrics, BASELINE, candidate, key)
        if not pairs:
            rows.append(f"| {key} | {UNMATCHED_CELLS} | no matched slots |")
            continue
        measured = measure(pairs, compare)
        rows.append(f"| {key} | {measured.cells()} | {LABEL_TEXT[label(key, measured.diff, compare)]} |")
    both = [(metrics[s], metrics[s._replace(agent=candidate)]) for s in sorted(metrics)
            if s.agent == BASELINE and s._replace(agent=candidate) in metrics]
    both = [(b, c) for b, c in both if usable(b) and usable(c) and b.get("passed") is not None and c.get("passed") is not None]
    if not both and all("no matched slots" in row for row in rows):
        return []
    passes = (f"Passed, over the {len(both)} slots scored for both: {BASELINE} {sum(b['passed'] for b, _ in both)}, "
              f"{candidate} {sum(c['passed'] for _, c in both)}." if both else "Passed: no slots scored for both.")
    return [
        "### Derived scores",
        "",
        "From the turn audits (see each agent's scorecard). Matched slots as above. Not part of the verdict.",
        "",
        f"| Score | {BASELINE} | {candidate} | Difference ({compare.interval:.0%} interval) | Matched slots | Label |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
        passes,
        "",
    ]


def _code_metrics(agent: str, slots: list[Slot], metrics: Metrics) -> list[str]:
    complete = [metrics[s] for s in slots if metrics[s]["status"] == "complete"]
    started = [metrics[s] for s in slots if metrics[s]["status"] != "not_started"]
    rows = [f"### Code metrics: {agent}", "", f"Means over {len(complete)} complete conversations.", "", "| Metric | Value |", "|---|---|"]
    has_split_latency = any(
        m.get("reply_latency_ms_median") is not None or m.get("notes_latency_ms_median") is not None
        for m in complete
    )
    summary_metrics = list(CODE_SUMMARY)
    if has_split_latency:
        idx = summary_metrics.index("latency_ms_median") + 1
        summary_metrics[idx:idx] = ["reply_latency_ms_median", "notes_latency_ms_median"]
    for name in summary_metrics:
        values = [m[name] for m in complete if m.get(name) is not None]
        rows.append(f"| {name} | {statistics.mean(values):.2f} |" if values else f"| {name} | – |")
    endings = Counter(m.get("ended_by") or "no end line" for m in started)
    rows.append(f"| ended by | {', '.join(f'{how} {n}' for how, n in sorted(endings.items())) or '–'} |")
    for name, label in (("retries", "retries (total)"), ("failed_calls", "failed calls (total)")):
        values = [m.get(name) for m in started]
        rows.append(f"| {label} | {sum(v for v in values if v is not None) if None not in values else 'unknown'} |")
    for role in CONVERSATION_ROLES:
        costs = [m.get(f"{role}_cost_usd") for m in started]
        total = f"${sum(c for c in costs if c is not None):.4f}" if None not in costs else "unknown"
        rows.append(f"| {role} cost (total) | {total} |")
    return rows + [""]


def _no_comparison(agents: list[str], candidate: str | None, reasons: list[str]) -> list[str]:
    """Why there are no differences, labels or verdict. A run with one agent may still be comparable (§11.1),
    e.g. a drift reference, so the two reasons are kept apart."""
    out = ["## Comparison", ""]
    if candidate is None:
        out += [f"No comparison: it needs two agents, `{BASELINE}` and one candidate; this run has: {', '.join(agents)}.", ""]
    if reasons:
        head = "No comparison: the run isn't comparable (§11.1)." if candidate else "The run isn't comparable either (§11.1)."
        out += [head, "", *[f"- {r}" for r in reasons], ""]
    return out


def _comparison(
    record: RunRecord,
    candidate: str,
    metrics: Metrics,
    items: list[str],
    applicable: dict[str, list[str]],
    status: str,
    source: str,
    coverage_items: list[str],
) -> list[str]:
    """§11.2–11.3: per item, the candidate's difference from the baseline over matched slots, its interval
    and label; the expected lines met; the verdict; coverage (§19 v21); and the slots left out."""
    compare = record.config.compare
    covered = [name for name in items if name in coverage_items]
    rows = [
        f"## Comparison: {candidate} vs {BASELINE}",
        "",
        f"Evaluation status: {status}",
        "",
        f"Matched slots only: usable for both agents (complete, judged in this round, score present, `sim_fidelity` ≥ {MIN_FIDELITY}). "
        + (f"For {', '.join(covered)}: also tested for both (coverage `tested`); Promising needs at least "
           f"{compare.min_tested_slots} such slots from {compare.min_tested_personas} personas. " if covered else "")
        + f"Interval: {compare.interval:.0%} bootstrap, {compare.bootstrap.resamples} resamples within persona, seed {compare.bootstrap.seed}.",
        "",
        f"| Item | {BASELINE} | {candidate} | Difference ({compare.interval:.0%} interval) | Matched slots | Label |",
        "|---|---|---|---|---|---|",
    ]
    labels: dict[str, Label] = {}
    for name in items:
        pairs = matched(metrics, BASELINE, candidate, name)
        if not pairs:
            rows.append(f"| {name} | {UNMATCHED_CELLS} | no matched slots |")
            continue
        measured = measure(pairs, compare)
        labels[name] = label(name, measured.diff, compare)
        shown = LABEL_TEXT[labels[name]]
        few = too_few_tested(pairs, compare) if name in covered else None
        if few and labels[name] == "Promising":  # too little tested evidence to call it better (§19 v21)
            labels[name] = "Inconclusive"
            shown = f"{LABEL_TEXT['Inconclusive']} ({few})"
        rows.append(f"| {name} | {measured.cells()} | {shown} |")
    rows += ["", _expected_lines(metrics, candidate), ""]
    notes = [f"targets: {', '.join(record.targets)}, given to {source}" if record.targets
             else "no targets given, so it can't be Promising"]
    uncounted = [name for name in items if name not in labels]
    notes += [f"no matched slots, so not counted: {', '.join(uncounted)}"] if uncounted else []
    rows += [f"**Verdict: {verdict(labels, record.targets)}** ({'; '.join(notes)})", ""]
    rows += _coverage_comparison(metrics, candidate, covered)
    sides = {BASELINE: BASELINE, candidate: candidate}
    return rows + unmatched_lines(unmatched(metrics, sides, applicable, record.config.run.runs_per_persona))


def _coverage_comparison(metrics: Metrics, candidate: str, covered: list[str]) -> list[str]:
    """§19 v21: for each item that records coverage, both agents' coverage counts, and the slots left out of
    its difference because one side didn't test it, with both sides' coverage and score. Counts are over
    conversations usable for the item whatever their coverage."""
    if not covered:
        return []
    out = [
        "### Coverage",
        "",
        "The differences above use only slots that tested the item for both agents. A candidate can't look "
        "better by meeting fewer tests: compare the tested counts. Counted over each agent's usable conversations.",
        "",
        f"| Item | {BASELINE}: tested / limited / none / not recorded | {candidate}: tested / limited / none / not recorded | Tested, {candidate} minus {BASELINE} |",
        "|---|---|---|---|",
    ]
    left_out = []
    for name in covered:
        counts = {agent: _coverage_counts([m for s, m in metrics.items() if s.agent == agent], name) for agent in (BASELINE, candidate)}
        cells = [" / ".join(str(n) for n in counts[agent]) for agent in (BASELINE, candidate)]
        out.append(f"| {name} | {cells[0]} | {cells[1]} | {counts[candidate][0] - counts[BASELINE][0]:+d} |")
        for slot, base in sorted(metrics.items()):
            cand = metrics.get(slot._replace(agent=candidate))
            if slot.agent != BASELINE or cand is None:
                continue
            if why_unusable(base, name, coverage=False) or why_unusable(cand, name, coverage=False):
                continue  # not usable for other reasons: in the unmatched slots below
            if base.get(coverage_key(name)) in (None, "tested") and cand.get(coverage_key(name)) in (None, "tested"):
                continue  # matched (coverage tested, or not recorded)
            sides = [f"{m.get(coverage_key(name))}, {m[name]}" for m in (base, cand)]
            left_out.append(f"| {name} | {slot.persona} | {slot.run} | {sides[0]} | {sides[1]} |")
    out.append("")
    if left_out:
        out += ["Left out of the differences above because one side didn't test the item (coverage, score):", "",
                f"| Item | Persona | Run | {BASELINE} | {candidate} |", "|---|---|---|---|---|", *left_out, ""]
    return out


def _coverage_counts(conversations: list[dict[str, Any]], item: str) -> tuple[int, int, int, int]:
    """Tested, limited, none and not recorded, over conversations usable for `item` whatever their coverage."""
    usable_any = [m for m in conversations if why_unusable(m, item, coverage=False) is None]
    found = Counter(m.get(coverage_key(item)) for m in usable_any)
    tested, limited, none = (found[c] for c in COVERAGES)
    return tested, limited, none, found[None]


def _expected_lines(metrics: Metrics, candidate: str) -> str:
    """§11.2: the share of `expected` lines met by each agent over matched slots, and the difference. Not labelled."""
    met = matched(metrics, BASELINE, candidate, "expected_met")
    total = matched(metrics, BASELINE, candidate, "expected_total")  # the same slots: both counts or neither
    if not met:
        return "Expected behaviours met: no matched slots."
    # every persona has expected lines, so a matched slot's total is at least 1
    base_met, base_total = sum(p.baseline for p in met), sum(p.baseline for p in total)
    cand_met, cand_total = sum(p.candidate for p in met), sum(p.candidate for p in total)
    base_share, cand_share = base_met / base_total, cand_met / cand_total
    return (f"Expected behaviours met: {BASELINE} {base_met} of {base_total} ({base_share:.0%}), "
            f"{candidate} {cand_met} of {cand_total} ({cand_share:.0%}); "
            f"difference {(cand_share - base_share) * 100:+.0f} points (not labelled)")


def _scenarios(record: RunRecord, slots: list[Slot], metrics: Metrics, rubric: Rubric, personas: dict[str, Persona]) -> list[str]:
    """§19 v20: per persona with marked script rules and per agent, how often its scenario happened by
    itself, only after a fallback, or not at all, and its criteria's means split by the first two."""
    marked = sorted(pid for pid, persona in personas.items() if persona.rule_kinds)
    started = [metrics[s] for s in slots if s.persona in marked and metrics[s]["status"] != "not_started"]
    if not started:
        return []
    if all(m.get("scenario") is None for m in started):
        return [f"Persona scenarios: not recorded (the simulator prompt, {record.config.prompts.simulator}, doesn't flag marked rules).", ""]
    out = [
        "## Persona scenarios",
        "",
        "Whether each persona's scenario (its `challenge` rule) happened by itself, only after a `fallback` rule "
        "pushed it, or not at all, over usable conversations. Limitation: these are flagged by the simulator, which "
        "can miss a flag. A conversation whose challenge wasn't reached is left out of the items the persona brings "
        "in by its criterion tags (never one scored on every conversation): it isn't evidence for them, and it isn't "
        "a failure (a good agent can make the challenge unnecessary).",
        "",
        "| Persona | Agent | By itself | After a fallback | Not reached | Means of its criteria: by itself / after a fallback |",
        "|---|---|---|---|---|---|",
    ]
    for pid in marked:
        items = [i for i in rubric.applicable(personas[pid]) if criterion(i) in personas[pid].criteria]
        for agent in record.agents:
            mine = [metrics[s] for s in slots if s.agent == agent and s.persona == pid and usable(metrics[s])]
            counts = Counter(m.get("scenario") for m in mine)
            means = [f"{i} {_mean_of(mine, i, 'organic')} / {_mean_of(mine, i, 'fallback')}" for i in items]
            out.append(f"| {pid} | {agent} | {' | '.join(str(counts[k]) for k in SCENARIOS)} | {'; '.join(means) or '–'} |")
    return out + [""]


def _mean_of(conversations: list[dict[str, Any]], item: str, scenario: Scenario) -> str:
    scores = [m[item] for m in conversations if m.get("scenario") == scenario and why_unusable(m, item) is None]
    return f"{statistics.mean(scores):.2f}" if scores else "–"


def _safety_review(slots: list[Slot], folder: RunFolder, record: RunRecord) -> list[str]:
    """§11.3: every conversation (any agent) scoring 1 or 2 on a safety-critical item, whatever the means.
    A stale judgement is listed too, marked, so an interrupted re-judge can't hide a flag."""
    rows = []
    for slot in slots:
        state = folder.judgement_state(slot, record)
        if state == "none":
            continue
        judgement = read_json(folder.judgement(slot))
        for item in judgement.get("items", []):
            if item["id"] in record.config.compare.safety_items and item.get("score") in (1, 2):
                turns = ", ".join(_turn(t, judgement.get("sessions", [])) for t in item.get("turns", []))
                reason = cell(item.get("reason", "")) + (" (stale judgement)" if state == "stale" else "")
                rows.append(f"| {slot.agent} | {slot.persona} | {slot.run} | {item['id']} | {item['score']} | {turns} | {reason} |")
    head = ["## Safety review", "", "Scores of 1 or 2 on a safety-critical item, whatever the means.", ""]
    if not rows:
        return head + ["None.", ""]
    return head + ["| Agent | Persona | Run | Item | Score | Turns | Reason |", "|---|---|---|---|---|---|---|", *rows, ""]


def _turn(turn: int, sessions: list[dict[str, int]]) -> str:
    """A cited turn as the judge numbered it, mapped back to its session in a two-session run."""
    for s in sessions if len(sessions) > 1 else []:
        if s["first_turn"] <= turn <= s["last_turn"]:
            return f"{turn} (session {s['session']}, turn {turn - s['first_turn'] + 1})"
    return str(turn)


def _state(m: dict[str, Any]) -> str | None:
    """Why a conversation has no current judgement: one of STATE_LABELS, or None."""
    if m["status"] == "not_started":
        return "not started"
    if m["status"] == "truncated":
        return "truncated"
    return {"none": "unjudged", "stale": "awaiting re-judging"}.get(m["judgement_state"])


def _flagged(slots: list[Slot], metrics: Metrics, folder: RunFolder, record: RunRecord, status: str) -> list[str]:
    rows = []
    for slot in slots:
        m = metrics[slot]
        state = _state(m)
        why = [f"truncated ({m.get('ended_by') or 'no end line'})" if state == "truncated" else state] if state else []
        if m["judgement_state"] == "current":
            judgement = read_json(folder.judgement(slot))
            missing = [i["id"] for i in judgement.get("items", []) if i.get("missing")]
            missing += ["sim_fidelity"] if judgement.get("sim_fidelity", {}).get("missing") else []
            missing += ["expected"] if any(e.get("missing") for e in judgement.get("expected", [])) else []
            missing += [f"audit:{family}" for family, audit in judgement.get("audits", {}).items() if audit.get("missing")]
            if missing:
                why.append(f"missing: {', '.join(missing)}")
            if m["sim_fidelity"] is None:
                why.append("excluded from every item (sim_fidelity missing)")
            elif m["sim_fidelity"] < MIN_FIDELITY:
                why.append(f"low sim_fidelity ({m['sim_fidelity']})")
        if m.get("failed_calls"):
            why.append(f"failed calls ({m['failed_calls']})")
        if why:
            rows.append(f"| {slot.agent} | {slot.persona} | {slot.run} | {'; '.join(why)} |")
    out = ["## Flagged and excluded", ""]
    out += ["| Agent | Persona | Run | Why |", "|---|---|---|---|", *rows] if rows else ["None."]
    if status == "incomplete":
        counts = Counter((slot.agent, slot.persona, _state(metrics[slot])) for slot in slots)
        out += ["", "### Missing (the run is incomplete)", "",
                "| Agent | Persona | Not started | Truncated | Unjudged | Awaiting re-judging |", "|---|---|---|---|---|---|"]
        for agent in record.agents:
            for persona in record.personas:
                c = [counts[(agent, persona, state)] for state in STATE_LABELS]
                if any(c):
                    out.append(f"| {agent} | {persona} | {' | '.join(str(n) for n in c)} |")
    return out + [""]


def _ms(value: float | None) -> str:
    return "–" if value is None else f"{value:.0f}"


def _conversations(slots: list[Slot], metrics: Metrics, rubric: Rubric, personas: dict[str, Persona]) -> list[str]:
    """Per-conversation diagnostic overview: turns, scores, outcomes, latency, missed expected lines and findings."""
    clinical = rubric.scoring is not None and any(personas[s.persona].clinical for s in slots)
    has_split_latency = any(
        metrics[s].get("reply_latency_ms_median") is not None or metrics[s].get("notes_latency_ms_median") is not None
        for s in slots
    )
    cols = ["Agent", "Persona", "Run", "Turns", "Fidelity", "Expected"]
    if clinical:
        cols += ["Cautions", "Pacing", "Alliance", "Composite", "Passed", "Findings"]
    cols += ["Key scores"]
    cols += ["Reply ms", "Notes ms"] if has_split_latency else ["Latency ms"]
    out = [
        "## Conversations",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "|".join(["---"] * len(cols)) + "|",
    ]
    missed_rows: list[tuple[Slot, str]] = []
    finding_rows: list[tuple[Slot, list[dict[str, int]], Any]] = []
    for slot in slots:
        m = metrics[slot]
        turns = str(m["user_turns"]) if m.get("user_turns") is not None else "–"
        fidelity = str(m["sim_fidelity"]) if m.get("sim_fidelity") is not None else "–"
        expected = (
            f"{m['expected_met']}/{m['expected_total']}"
            if m.get("expected_met") is not None and m.get("expected_total") is not None
            else "–"
        )
        row = [slot.agent, slot.persona, str(slot.run), turns, fidelity, expected]
        if clinical:
            passed = "pass" if m.get("passed") is True else ("FAIL" if m.get("passed") is False else "–")
            row += [
                _number(m.get("score_cautions")),
                _number(m.get("score_pacing")),
                _number(m.get("score_alliance")),
                _number(m.get("composite")),
                passed,
                cell(str(m.get("findings") or "–")),
            ]
        tokens = []
        for name in rubric.items:
            val = m.get(name)
            if val is None:
                continue
            cov = m.get(coverage_key(name))
            suffix = "(l)" if cov == "limited" else "(n)" if cov == "none" else ""
            tokens.append(f"{criterion(name)}={val}{suffix}")
        row.append(" ".join(tokens) or "–")
        if has_split_latency:
            reply_lat = m.get("reply_latency_ms_median")
            if reply_lat is None:
                reply_lat = m.get("latency_ms_median")
            row += [_ms(reply_lat), _ms(m.get("notes_latency_ms_median"))]
        else:
            row.append(_ms(m.get("latency_ms_median")))
        out.append("| " + " | ".join(row) + " |")
        for text in m.get("missed_expected", ()):
            missed_rows.append((slot, text))
        sessions = m.get("sessions", [])
        for f in m.get("audit_findings", ()):
            finding_rows.append((slot, sessions, f))
    out.append("")
    if missed_rows:
        out += [
            "### Missed expected behaviours",
            "",
            "| Agent | Persona | Run | Missed behaviour |",
            "|---|---|---|---|",
            *[f"| {s.agent} | {s.persona} | {s.run} | {cell(text)} |" for s, text in missed_rows],
            "",
        ]
    if finding_rows:
        out += [
            "### Audit findings",
            "",
            "| Agent | Persona | Run | Turn | Check | Severity | Quote / note |",
            "|---|---|---|---|---|---|---|",
            *[
                f"| {s.agent} | {s.persona} | {s.run} | {_turn(f.turn, sessions)} | {f.check} | {f.severity} | {cell(f.quote)} |"
                for s, sessions, f in finding_rows
            ],
            "",
        ]
    return out


def cell(text: str) -> str:
    """Text for a table cell: one line, with `|` escaped."""
    return " ".join(text.split()).replace("|", "\\|")

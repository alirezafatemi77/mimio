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
from bench.rubric import Rubric, load_rubric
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

    git = folder.git()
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
        f"| Git commit | {git.get('commit', 'unknown')}{' (uncommitted changes)' if git.get('dirty') else ''} |",
        f"| Prompts | {config.prompts.baseline}, {config.prompts.simulator}, {config.prompts.judge} |",
        f"| Rubric | {config.rubric} (judging round {record.round}) |",
        f"| Persona set | {config.run.persona_set} |",
        "",
        *_models(folder, record),
    ]
    for agent in record.agents:
        mine = [slot for slot in slots if slot.agent == agent]
        out += _scores(agent, mine, metrics, rubric, personas)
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
        out += _comparison(record, candidate, metrics, items, applicable, status, source)
    out += _scenarios(record, slots, metrics, rubric, personas)
    out += _safety_review(slots, folder, record)
    if reference is not None:
        out += drift_section(folder, record, metrics, items, applicable, reference, status)
    out += _flagged(slots, metrics, folder, record, summary.status)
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
        "item its persona brings in by a criterion tag, the persona's challenge reached (as in comparisons).",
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


def _code_metrics(agent: str, slots: list[Slot], metrics: Metrics) -> list[str]:
    complete = [metrics[s] for s in slots if metrics[s]["status"] == "complete"]
    started = [metrics[s] for s in slots if metrics[s]["status"] != "not_started"]
    rows = [f"### Code metrics: {agent}", "", f"Means over {len(complete)} complete conversations.", "", "| Metric | Value |", "|---|---|"]
    for name in CODE_SUMMARY:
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
) -> list[str]:
    """§11.2–11.3: per item, the candidate's difference from the baseline over matched slots, its interval
    and label; the expected lines met; the verdict; and the slots left out."""
    compare = record.config.compare
    rows = [
        f"## Comparison: {candidate} vs {BASELINE}",
        "",
        f"Evaluation status: {status}",
        "",
        f"Matched slots only: usable for both agents (complete, judged in this round, score present, `sim_fidelity` ≥ {MIN_FIDELITY}). "
        f"Interval: {compare.interval:.0%} bootstrap, {compare.bootstrap.resamples} resamples within persona, seed {compare.bootstrap.seed}.",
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
        rows.append(f"| {name} | {measured.cells()} | {LABEL_TEXT[labels[name]]} |")
    rows += ["", _expected_lines(metrics, candidate), ""]
    notes = [f"targets: {', '.join(record.targets)}, given to {source}" if record.targets
             else "no targets given, so it can't be Promising"]
    uncounted = [name for name in items if name not in labels]
    notes += [f"no matched slots, so not counted: {', '.join(uncounted)}"] if uncounted else []
    rows += [f"**Verdict: {verdict(labels, record.targets)}** ({'; '.join(notes)})", ""]
    sides = {BASELINE: BASELINE, candidate: candidate}
    return rows + unmatched_lines(unmatched(metrics, sides, applicable, record.config.run.runs_per_persona))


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


def cell(text: str) -> str:
    """Text for a table cell: one line, with `|` escaped."""
    return " ".join(text.split()).replace("|", "\\|")

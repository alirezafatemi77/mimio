"""The drift check (bench spec §11.4): this run's baseline against a reference run's, e.g. `baseline-v1`.

Asked for with `bench report <run_dir> --drift <reference_dir>`, for that report only. It makes no model
calls, and a flag never triggers extra runs: Potential Drift asks for a look by hand.
"""

from bench.compare import BASELINE, UNMATCHED_CELLS, matched, measure, unmatched, unmatched_lines, why_not_comparable
from bench.config import Compare, Role
from bench.files import read_json
from bench.llm import Served, log_is_whole, read_logged_calls
from bench.metrics import CONVERSATION_ROLES, Metrics, conversation_metrics
from bench.run_folder import RunFolder, RunRecord

REFERENCE = "reference"  # the reference run's baseline, keyed apart from this run's in one Metrics


def drift_flag(item: str, diff: float, compare: Compare) -> bool:
    """An always-applied item (`compare.drift_items`) that moved by `threshold` or more, either way."""
    return item in compare.drift_items and abs(diff) >= compare.threshold


def why_no_drift_check(run: RunRecord, run_status: str, ref: RunRecord, ref_status: str) -> list[str]:
    """Why the two baselines can't be compared; empty if they can. Both runs must be comparable (§11.1)
    and use the same baseline prompt, persona set and rubric."""
    reasons = []
    for name, record, status in (("this run", run, run_status), ("the reference", ref, ref_status)):
        if BASELINE not in record.agents:
            reasons.append(f"{name} has no `{BASELINE}` conversations")
        reasons += [f"{name} isn't comparable (§11.1): {r}" for r in why_not_comparable(record, status)]
    for what, mine, theirs in (
        ("baseline prompt", run.config.prompts.baseline, ref.config.prompts.baseline),
        ("persona set", run.config.run.persona_set, ref.config.run.persona_set),
        ("rubric", run.config.rubric, ref.config.rubric),
    ):
        if mine != theirs:
            reasons.append(f"the {what} differs: {mine} here, {theirs} in the reference")
    return reasons


def served(folder: RunFolder, record: RunRecord) -> dict[Role, Served | None]:
    """What served the baseline's conversations, by role; other agents' calls don't count. The agent and
    simulator from the run's calls (None, unknown, if calls.jsonl is damaged: a lost line could hold a
    different model); the judge from its current judgements, so an earlier judging round (before a
    `judge --all`) doesn't count."""
    slots = [s for s in record.planned() if s.agent == BASELINE]
    ids = {s.id for s in slots}
    whole = log_is_whole(folder.calls_log, folder.cost_file)
    calls = [c for c in read_logged_calls(folder.calls_log) if c.error is None and c.conversation in ids]
    by_role: dict[Role, Served | None] = {}
    for role in ("agent", "user_sim"):
        made = [c for c in calls if c.role == role]
        by_role[role] = Served.of((c.returned_model for c in made), (c.system_fingerprint for c in made)) if whole else None
    current = [s for s in slots if folder.judgement_state(s, record) == "current"]
    judged = [read_json(folder.judgement(s)).get("served", {}) for s in current]
    by_role["judge"] = Served.of(
        (m for j in judged for m in j.get("models", [])), (f for j in judged for f in j.get("fingerprints", []))
    )
    return by_role


def drift_section(
    folder: RunFolder,
    record: RunRecord,
    metrics: Metrics,
    items: list[str],
    applicable: dict[str, list[str]],
    reference: RunFolder,
    status: str,
) -> list[str]:
    """The drift table for `items` (each persona's in `applicable`), the slots left out, and the served
    models; or why the drift check is not comparable."""
    ref_record = reference.load_record()
    out = [f"## Drift check: {BASELINE} vs {reference.path.name}", "", f"Evaluation status: {status}", ""]
    reasons = why_no_drift_check(record, folder.status(record).status, ref_record, reference.status(ref_record).status)
    if reasons:
        return out + ["The drift check is not comparable (§11.4):", "", *[f"- {r}" for r in reasons], ""]

    compare = record.config.compare
    both: Metrics = {s._replace(agent=REFERENCE): conversation_metrics(reference, ref_record, s)
                     for s in ref_record.planned() if s.agent == BASELINE}
    both |= {s: m for s, m in metrics.items() if s.agent == BASELINE}
    out += [
        f"This run's baseline against the reference's, over matched slots (usable in both runs). Flagged: an "
        f"always-applied item that moved by {compare.threshold} or more, or a role served by another model or "
        "fingerprint. A flag asks for a look by hand; it never triggers extra runs.",
        "",
        f"| Item | Reference | This run | Difference ({compare.interval:.0%} interval) | Matched slots | Flag |",
        "|---|---|---|---|---|---|",
    ]
    flagged, uncompared = [], []
    for name in items:
        pairs = matched(both, REFERENCE, BASELINE, name)  # Pair.baseline: the reference's score; .candidate: this run's
        if not pairs:
            out.append(f"| {name} | {UNMATCHED_CELLS} | no matched slots |")
            if name in compare.drift_items:
                uncompared.append(f"{name} (no matched slots)")  # it could have raised a flag
            continue
        measured = measure(pairs, compare)
        if drift_flag(name, measured.diff, compare):
            flag = "Potential Drift"
            flagged.append(f"{name} ({measured.diff:+.2f})")
        else:
            flag = "–" if name in compare.drift_items else "not flagged (not always applied)"
        out.append(f"| {name} | {measured.cells()} | {flag} |")

    runs = record.config.run.runs_per_persona
    out += [""] + unmatched_lines(unmatched(both, {REFERENCE: "reference", BASELINE: "this run"}, applicable, runs))

    out += ["| Role | Reference served | This run served | Flag |", "|---|---|---|---|"]
    theirs, mine = served(reference, ref_record), served(folder, record)
    for role in CONVERSATION_ROLES:
        a, b = theirs[role], mine[role]
        if a is None or b is None:
            shown = [str(s) if s is not None else "unknown (calls.jsonl damaged)" for s in (a, b)]
            out.append(f"| {role} | {shown[0]} | {shown[1]} | not compared (calls.jsonl damaged) |")
            uncompared.append(f"{role} (calls.jsonl damaged)")
            continue
        if not a.models or not b.models:
            out.append(f"| {role} | {a} | {b} | not compared (no calls) |")
            uncompared.append(f"{role} (no calls)")
            continue
        changed = [what for what, x, y in (("model", a.models, b.models), ("fingerprint", a.fingerprints, b.fingerprints)) if x != y]
        if changed:
            flagged.append(f"{role} ({', '.join(changed)})")
        out.append(f"| {role} | {a} | {b} | {'Potential Drift' if changed else '–'} |")
    summary = f"**Potential Drift:** {', '.join(flagged)}." if flagged else "**No Potential Drift.**"
    if uncompared:
        summary += f" Not compared: {', '.join(uncompared)}."  # never a quiet "no drift" for what wasn't checked
    return out + ["", summary, ""]

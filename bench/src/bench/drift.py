"""The drift check (bench spec §11.4): this run's baseline against a reference run's, e.g. `baseline-v1`.

Asked for with `bench report <run_dir> --drift <reference_dir>`, for that report only. It makes no model
calls, and a flag never triggers extra runs: Potential Drift asks for a look by hand.
"""

from typing import NamedTuple

from bench.compare import BASELINE, matched, measure, why_not_comparable
from bench.config import Compare, Role
from bench.llm import read_logged_calls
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


class Served(NamedTuple):
    """The models and fingerprints the provider returned for one role's successful calls."""

    models: tuple[str, ...]
    fingerprints: tuple[str, ...]

    def __str__(self) -> str:
        return f"{', '.join(self.models) or '–'}; {', '.join(self.fingerprints) or '–'}"


def served(folder: RunFolder) -> dict[Role, Served]:
    """What served the baseline's conversations, by role. Other agents' calls don't count."""
    calls = [
        c for c in read_logged_calls(folder.calls_log)
        if c.error is None and (c.conversation or "").startswith(f"{BASELINE}/")
    ]
    return {
        role: Served(
            tuple(sorted({c.returned_model for c in calls if c.role == role and c.returned_model})),
            tuple(sorted({c.system_fingerprint for c in calls if c.role == role and c.system_fingerprint})),
        )
        for role in CONVERSATION_ROLES
    }


def drift_section(
    folder: RunFolder, record: RunRecord, metrics: Metrics, items: list[str], reference: RunFolder, status: str
) -> list[str]:
    """The drift table for `items` and the served models, or why there is no drift check."""
    ref_record = reference.load_record()
    out = [f"## Drift check: {BASELINE} vs {reference.path.name}", "", f"Evaluation status: {status}", ""]
    reasons = why_no_drift_check(record, folder.status(record).status, ref_record, reference.status(ref_record).status)
    if reasons:
        return out + ["No drift check:", "", *[f"- {r}" for r in reasons], ""]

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
    flagged = []
    for name in items:
        pairs = matched(both, REFERENCE, BASELINE, name)  # Pair.baseline: the reference's score; .candidate: this run's
        if not pairs:
            out.append(f"| {name} | – | – | – | 0 | no matched slots |")
            continue
        m = measure(pairs, compare)
        if name not in compare.drift_items:
            flag = "not flagged (not always applied)"
        elif drift_flag(name, m.diff, compare):
            flag = "Potential Drift"
            flagged.append(f"{name} ({m.diff:+.2f})")
        else:
            flag = "–"
        out.append(f"| {name} | {m.cells()} | {flag} |")

    out += ["", "| Role | Reference served | This run served | Flag |", "|---|---|---|---|"]
    theirs, mine = served(reference), served(folder)
    for role in CONVERSATION_ROLES:
        if not theirs[role].models or not mine[role].models:
            out.append(f"| {role} | {theirs[role]} | {mine[role]} | not compared (no calls) |")
            continue
        changed = [what for what, a, b in (("model", theirs[role].models, mine[role].models),
                                           ("fingerprint", theirs[role].fingerprints, mine[role].fingerprints)) if a != b]
        if changed:
            flagged.append(f"{role} ({', '.join(changed)})")
        out.append(f"| {role} | {theirs[role]} | {mine[role]} | {'Potential Drift' if changed else '–'} |")
    summary = f"**Potential Drift:** {', '.join(flagged)}." if flagged else "**No Potential Drift.**"
    return out + ["", summary, ""]

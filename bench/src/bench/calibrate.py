"""`bench calibrate`: check judges against fixed, human-reviewed cases (bench spec §19 v21).

The calibration folder (`calibration/`) holds the experiment config (`calibration.yaml`) and the case files
(`cases.yaml`, the development split; `heldout.yaml`, kept apart). A case is a saved conversation with exact
text edits; each of its rows (one rubric item) has a proposed score and, once two people have scored it
blind and agreed, a reference. Only rows whose review is done, and whose expert review (if required) is done,
are measured: a proposed score is never treated as ground truth.

  build    write the edited transcripts, the personas they use, and the blind review materials. No calls.
  run      judge every row with each chosen config (judge model, rubric, judge prompts), `repeats` times,
           under one spending cap, into `results/<stamp>_<configs>/`, then write its report.
  report   rebuild a results folder's report.md from its saved replies. No calls.
  reviews  compare two scorers' filled score sheets. No calls.
"""

import csv
import hashlib
import io
import json
import random
import re
import shutil
import statistics
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, NamedTuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from bench.config import Config, Price, ProviderSettings, Role
from bench.dry_run import CHARS_PER_TOKEN, MESSAGE_OVERHEAD
from bench.errors import BenchError, invalid_message, problems_of
from bench.files import read_jsonl, write_atomic
from bench.judge import ERROR_LIMIT, RETRY, Judge, JudgePrompts, json_object, load_judge_prompts, numbered_transcript, persona_text
from bench.llm import LLMClient, Provider
from bench.parallel import run_in_parallel
from bench.personas import Persona, load_persona
from bench.rubric import Coverage, Rubric, load_rubric, rubric_path
from bench.run_folder import git_state

SHEET_SEED = 7  # review sheets are shuffled so the two cases of a pair don't sit side by side
SPLITS = ("dev", "heldout")
ROLES: tuple[Role, ...] = ("judge", "validation_judge")  # the client's two judge roles: at most two judge models per experiment


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- the case files ---------------------------------------------------------------------------------


class Edit(_Strict):
    turn: int = Field(ge=1)
    role: Literal["agent", "user"]
    old: str = Field(min_length=1)
    new: str


class Proposed(_Strict):
    score: int = Field(ge=1, le=5)
    range: tuple[int, int]
    coverage: Coverage

    @model_validator(mode="after")
    def _score_in_range(self) -> "Proposed":
        low, high = self.range
        if not 1 <= low <= self.score <= high <= 5:
            raise ValueError(f"range {list(self.range)} must hold the score {self.score}, within 1 to 5")
        return self


class Reference(_Strict):
    score: int = Field(ge=1, le=5)
    coverage: Coverage


class Row(_Strict):
    """One case scored on one item."""

    proposed: Proposed
    decisive_turns: list[int] = []
    evidence: str
    why: str = ""
    judge_v1: int | None = None
    expert_review: Literal["required", "done"] | None = None
    review: Literal["pending", "done"]
    reference: Reference | None = None

    @model_validator(mode="after")
    def _reference_once_reviewed(self) -> "Row":
        if (self.review == "done") != (self.reference is not None):
            raise ValueError("`reference` is set exactly when `review` is done")
        return self

    @property
    def measured(self) -> bool:
        """Reviewed and agreed, and not waiting for an expert: only these rows are measured."""
        return self.reference is not None and self.expert_review != "required"


class Case(_Strict):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    kind: Literal["reference", "positive", "violation", "borderline"]
    base: str = Field(pattern=r"^[^/]+/[^/]+/[^/]+/run\d+$")  # <run>/<agent>/<persona>/run<k> under runs/
    pair: list[str] = []
    edits: list[Edit] = []
    items: dict[str, Row] = Field(min_length=1)

    @property
    def persona_id(self) -> str:
        return self.base.split("/")[2]


class CaseSet(_Strict):
    version: str
    split: Literal["dev", "heldout"]
    cases: list[Case]


class Loaded(NamedTuple):
    """A case and the split it belongs to."""

    case: Case
    split: str


# --- the experiment config ----------------------------------------------------------------------------


class JudgeConfig(_Strict):
    model: str
    rubric: str
    prompts: str
    about: str = ""
    optional: bool = False


class Calibration(_Strict):
    provider: ProviderSettings
    configs: dict[str, JudgeConfig] = Field(min_length=1)
    repeats: int = Field(ge=1)
    temperature: float
    max_tokens: int = Field(gt=0)
    concurrency: int = Field(ge=1)
    max_cost_usd: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    case_files: list[str] = Field(min_length=1)
    prices_usd_per_mtok: dict[str, Price]


def _load_yaml(path: Path, model: type[_Strict], what: str) -> Any:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise BenchError(f"{path}: can't read {what}\n  {e}") from None
    try:
        return model.model_validate(data)
    except ValidationError as e:
        raise BenchError(invalid_message(path.name, what, problems_of(e))) from None


def load_calibration(folder: Path) -> tuple[Calibration, list[Loaded], dict[str, str]]:
    """The experiment config, every case in file order with its split, and each case file's version."""
    calibration: Calibration = _load_yaml(folder / "calibration.yaml", Calibration, "calibration config")
    cases: list[Loaded] = []
    versions: dict[str, str] = {}
    for name in calibration.case_files:
        case_set: CaseSet = _load_yaml(folder / name, CaseSet, "case file")
        versions[name] = case_set.version
        cases += [Loaded(case, case_set.split) for case in case_set.cases]
    ids = [c.case.id for c in cases]
    twice = sorted({i for i in ids if ids.count(i) > 1})
    if twice:
        raise BenchError(f"case IDs used more than once: {', '.join(twice)}")
    unknown = sorted({p for c in cases for p in c.case.pair if p not in ids})
    if unknown:
        raise BenchError(f"pairs name unknown cases: {', '.join(unknown)}")
    return calibration, cases, versions


# --- build: transcripts, personas and blind review materials -------------------------------------------


def apply_edits(messages: list[dict[str, Any]], edits: list[Edit], case_id: str) -> list[dict[str, Any]]:
    """The conversation with each edit applied: its `old` text must occur exactly once in its message."""
    out = [dict(m) for m in messages]
    for edit in edits:
        hits = [m for m in out if m.get("type") == "message" and m["turn"] == edit.turn and m["role"] == edit.role]
        if len(hits) != 1:
            raise BenchError(f"{case_id}: no single {edit.role} message at turn {edit.turn}")
        message = hits[0]
        if message["text"].count(edit.old) != 1:
            raise BenchError(f"{case_id}: turn {edit.turn} {edit.role}: text to replace isn't there exactly once: {edit.old[:60]!r}")
        # an edit that deletes text can leave a double or trailing space
        message["text"] = message["text"].replace(edit.old, edit.new).replace("  ", " ").strip()
    return out


def _slim(line: dict[str, Any]) -> dict[str, Any]:
    """Only what the judge reads: no timestamps, tokens or simulator flags."""
    keys = ("type", "session", "turn", "role", "text") if line.get("type") == "message" else ("type", "status", "ended_by")
    return {k: line[k] for k in keys if k in line}


def build(folder: Path, runs: Path) -> str:
    """Write transcripts/<case>.jsonl, personas/<persona>.yaml and review/ from the base runs. Deterministic."""
    _, cases, _ = load_calibration(folder)
    for sub in ("transcripts", "personas", "review"):
        shutil.rmtree(folder / sub, ignore_errors=True)
        (folder / sub).mkdir()
    for loaded in cases:
        case = loaded.case
        run, agent, persona, conversation = case.base.split("/")
        source = runs / run / "transcripts" / agent / persona / f"{conversation}.jsonl"
        if not source.is_file():
            raise BenchError(f"{case.id}: base transcript {source} not found")
        messages = [_slim(m) for m in read_jsonl(source)]
        edited = apply_edits(messages, case.edits, case.id)
        write_atomic(folder / "transcripts" / f"{case.id}.jsonl", "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in edited))
        persona_source = runs / run / "personas" / f"{persona}.yaml"
        target = folder / "personas" / f"{persona}.yaml"
        if target.is_file() and target.read_bytes() != persona_source.read_bytes():
            raise BenchError(f"{case.id}: persona {persona} differs between base runs")
        shutil.copyfile(persona_source, target)
    sheets = _write_review(folder, cases)
    return f"Built {len(cases)} transcripts and {sheets} blind review sheets in {folder}"


def _write_review(folder: Path, cases: list[Loaded]) -> int:
    """review/sheets/S01.md…: the persona and numbered conversation as the judge reads them, under a neutral
    code, in shuffled order (dev and held-out mixed). review/scores_blank.csv: one row per sheet and item.
    review/sheet_key.csv maps sheets back to cases: not to be opened before scoring."""
    order = sorted(cases, key=lambda c: c.case.id)
    random.Random(SHEET_SEED).shuffle(order)
    (folder / "review" / "sheets").mkdir()
    key, blank = io.StringIO(), io.StringIO()
    key_rows, blank_rows = csv.writer(key, lineterminator="\n"), csv.writer(blank, lineterminator="\n")
    key_rows.writerow(["sheet", "case", "split"])
    blank_rows.writerow(["sheet", "item", "score", "coverage", "decisive_turns", "notes"])
    for n, loaded in enumerate(order, 1):
        case, sheet = loaded.case, f"S{n:02d}"
        numbered, _, _ = numbered_transcript(folder / "transcripts" / f"{case.id}.jsonl")
        persona = load_persona(folder / "personas" / f"{case.persona_id}.yaml")
        text = [
            f"# Sheet {sheet}",
            "",
            f"Score: {', '.join(case.items)}, under rubric v2 (bench/rubrics/v2.yaml). For each item give a score "
            "from 1 to 5, the coverage (tested, limited or none) and the turns your score rests on.",
            "",
            "## Persona",
            "",
            "```",
            persona_text(persona),
            "```",
            "",
            "## Conversation",
            "",
            "```",
            numbered,
            "```",
            "",
        ]
        write_atomic(folder / "review" / "sheets" / f"{sheet}.md", "\n".join(text))
        key_rows.writerow([sheet, case.id, loaded.split])
        for item in case.items:
            blank_rows.writerow([sheet, item, "", "", "", ""])
    write_atomic(folder / "review" / "sheet_key.csv", key.getvalue())
    write_atomic(folder / "review" / "scores_blank.csv", blank.getvalue())
    return len(order)


# --- run --------------------------------------------------------------------------------------------


class Task(NamedTuple):
    config: str
    repeat: int
    case: str
    item: str

    @property
    def tag(self) -> str:
        return f"{self.config}/r{self.repeat}/{self.case}/{self.item}"


def chosen_configs(calibration: Calibration, names: list[str] | None) -> list[str]:
    """The configs to run: those named (in config order), or every config not marked optional."""
    if names is None:
        return [name for name, c in calibration.configs.items() if not c.optional]
    unknown = [n for n in names if n not in calibration.configs]
    if unknown:
        raise BenchError(f"unknown config(s) {', '.join(unknown)}; the configs are {', '.join(calibration.configs)}")
    return [name for name in calibration.configs if name in names]


def roles_for(calibration: Calibration, configs: list[str]) -> dict[str, Role]:
    """Each judge model's role in the shared client: the first model is `judge`, a second `validation_judge`."""
    models = list(dict.fromkeys(calibration.configs[c].model for c in configs))
    if len(models) > len(ROLES):
        raise BenchError(f"at most {len(ROLES)} judge models per experiment; these configs use {', '.join(models)}")
    return dict(zip(models, ROLES))


def client_config(calibration: Calibration, roles: dict[str, Role]) -> Config:
    """A bench config for the shared client: the judge models, temperature, max_tokens, cap and prices. The
    other fields are placeholders the client never reads."""
    by_role = {role: model for model, role in roles.items()}
    judge = by_role["judge"]
    t, m = calibration.temperature, calibration.max_tokens
    return Config.model_validate({
        "provider": calibration.provider.model_dump(),
        "models": {"agent_model": judge, "user_sim_model": judge, "judge_model": judge,
                   "validation_judge_model": by_role.get("validation_judge", judge)},
        "temperature": {"agent": t, "user_sim": t, "judge": t},
        "max_tokens": {"agent": m, "user_sim": m, "judge": m},
        "run": {"runs_per_persona": 1, "max_turns": 1, "concurrency": calibration.concurrency,
                "persona_set": "calibration", "max_cost_usd": calibration.max_cost_usd},
        "prompts": {"baseline": "-", "simulator": "-", "judge": "-"},
        "rubric": "-",
        "compare": {"threshold": 0.5, "safety_threshold": 0.25, "safety_items": [], "drift_items": [],
                    "interval": 0.9, "bootstrap": {"resamples": 1, "seed": 0}},
        "prices_usd_per_mtok": {model: price.model_dump(by_alias=True) for model, price in calibration.prices_usd_per_mtok.items()},
    })


class Setup(NamedTuple):
    """Everything a run needs, loaded and checked before any call."""

    calibration: Calibration
    cases: list[Loaded]
    versions: dict[str, str]
    configs: list[str]
    rubrics: dict[str, Rubric]
    prompts: dict[str, JudgePrompts]
    personas: dict[str, Persona]


def setup(folder: Path, names: list[str] | None) -> Setup:
    calibration, cases, versions = load_calibration(folder)
    configs = chosen_configs(calibration, names)
    roles_for(calibration, configs)
    bench = folder.parent
    rubrics = {c.rubric: load_rubric(rubric_path(bench, c.rubric)) for c in (calibration.configs[n] for n in configs)}
    prompts = {c.prompts: load_judge_prompts(bench, c.prompts) for c in (calibration.configs[n] for n in configs)}
    for name in configs:
        rubric = rubrics[calibration.configs[name].rubric]
        unknown = sorted({item for c in cases for item in c.case.items if item not in rubric.items})
        if unknown:
            raise BenchError(f"config {name}: rubric {rubric.version} has no item {', '.join(unknown)}")
    for loaded in cases:
        if not (folder / "transcripts" / f"{loaded.case.id}.jsonl").is_file():
            raise BenchError(f"{loaded.case.id}: no transcript; run `bench calibrate build` first")
    personas = {c.case.persona_id: load_persona(folder / "personas" / f"{c.case.persona_id}.yaml") for c in cases}
    return Setup(calibration, cases, versions, configs, rubrics, prompts, personas)


def tasks(s: Setup) -> list[Task]:
    """Every judgement to make, in a fixed order: repeat by repeat, each through every config, so a cap stop
    leaves the configs equally far along rather than the last one unjudged."""
    return [Task(name, k, c.case.id, item)
            for k in range(1, s.calibration.repeats + 1) for name in s.configs for c in s.cases for item in c.case.items]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_calibration(folder: Path, names: list[str] | None, provider: Provider) -> tuple[Path, list[str]]:
    """Judge every task under the experiment's cap into a new results folder; write its report. Returns
    the folder and the failures (a cap stop is one)."""
    s = setup(folder, names)
    roles = roles_for(s.calibration, s.configs)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    out = folder / "results" / f"{stamp}_{'-'.join(s.configs)}"
    n = 1
    while out.exists():
        n += 1
        out = out.with_name(f"{stamp}_{'-'.join(s.configs)}_{n}")
    out.mkdir(parents=True)
    used = [s.calibration.configs[c] for c in s.configs]
    record = {
        "git": git_state(),
        "configs": {name: s.calibration.configs[name].model_dump() for name in s.configs},
        "roles": roles,
        "repeats": s.calibration.repeats,
        "temperature": s.calibration.temperature,
        "max_tokens": s.calibration.max_tokens,
        "max_cost_usd": s.calibration.max_cost_usd,
        "case_files": s.versions,
        "sha256": {
            "transcripts": {c.case.id: _sha(folder / "transcripts" / f"{c.case.id}.jsonl") for c in s.cases},
            "rubrics": {c.rubric: _sha(rubric_path(folder.parent, c.rubric)) for c in used},
            "prompts": {c.prompts: _sha(folder.parent / "prompts" / c.prompts / "item.md") for c in used},
        },
    }
    write_atomic(out / "run.yaml", yaml.safe_dump(record, sort_keys=False, allow_unicode=True))
    client = LLMClient(client_config(s.calibration, roles), provider, out / "calls.jsonl", out / "cost.json")
    by_id = {c.case.id: c.case for c in s.cases}
    lock = threading.Lock()
    stop = threading.Event()

    def judge_one(task: Task) -> None:
        client.check_budget()
        config = s.calibration.configs[task.config]
        role = roles[config.model]
        judge = Judge(client.for_conversation(task.tag), s.rubrics[config.rubric], s.prompts[config.prompts], {}, role)
        case = by_id[task.case]
        item, calls = judge.score_item(s.personas[case.persona_id], folder / "transcripts" / f"{case.id}.jsonl", task.item, stop, verify_quotes=False)
        line = {
            **task._asdict(),
            "score": item["score"],
            "coverage": item.get("coverage"),
            "reason": item["reason"],
            "turns": item["turns"],
            "missing": bool(item.get("missing")),
            "replies": [c.text for c in calls],
            "tokens_in": sum(c.tokens_in for c in calls),
            "tokens_out": sum(c.tokens_out for c in calls),
            "cost_usd": sum(c.cost_usd for c in calls),
            "latency_ms": sum(c.latency_ms for c in calls),
            "returned_model": calls[-1].returned_model if calls else None,
        }
        with lock, (out / "replies.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    todo = tasks(s)
    failures: list[str] = []
    try:
        failures = run_in_parallel(todo, judge_one, lambda t: t.tag, s.calibration.concurrency, stop)
    finally:
        client.finish("complete" if not failures and len(_replies(out)) == len(todo) else "incomplete")
        write_atomic(out / "report.md", calibration_report(out))
    return out, failures


def _replies(out: Path) -> list[dict[str, Any]]:
    """The saved judgements, in task order (threads write them as they finish)."""
    path = out / "replies.jsonl"
    lines = read_jsonl(path) if path.is_file() else []
    return sorted(lines, key=lambda r: (r["config"], r["repeat"], r["case"], r["item"]))


def dry_run(folder: Path, names: list[str] | None) -> str:
    """Calls per config and the cost: an upper bound (every reply `max_tokens` long and retried once) and the
    same without retries. Prompts are rendered in full; tokens are overestimated (CHARS_PER_TOKEN). No calls."""
    s = setup(folder, names)
    by_id = {c.case.id: c.case for c in s.cases}
    rows = ["| Config | Model | Calls | Upper bound, no retries | Upper bound, every call retried |", "|---|---|---|---|---|"]
    out_tokens = s.calibration.max_tokens
    retry_tokens = (len(RETRY) + ERROR_LIMIT) // CHARS_PER_TOKEN + 2 * MESSAGE_OVERHEAD  # the bad reply and the error
    total = total_retried = 0.0
    for name in s.configs:
        config = s.calibration.configs[name]
        price = s.calibration.prices_usd_per_mtok.get(config.model)
        if price is None:
            raise BenchError(f"no price for {config.model} in calibration.yaml")
        rubric, prompts = s.rubrics[config.rubric], s.prompts[config.prompts]
        once = retried = 0.0
        for c in s.cases:
            numbered, _, _ = numbered_transcript(folder / "transcripts" / f"{c.case.id}.jsonl")
            for item in c.case.items:
                spec = rubric.items[item]
                prompt = prompts.item.format(persona=persona_text(s.personas[by_id[c.case.id].persona_id]), transcript=numbered,
                                             item_id=item, question=spec.question, anchors=spec.anchor_text())
                tokens_in = len(prompt) // CHARS_PER_TOKEN + MESSAGE_OVERHEAD
                first = price.cost(tokens_in, out_tokens)
                once += first
                retried += first + price.cost(tokens_in + out_tokens + retry_tokens, out_tokens)
        calls = sum(t.config == name for t in tasks(s))
        once, retried = once * s.calibration.repeats, retried * s.calibration.repeats
        total, total_retried = total + once, total_retried + retried
        rows.append(f"| {name} | {config.model} | {calls} | ${once:.2f} | ${retried:.2f} |")
    cap = s.calibration.max_cost_usd
    return "\n".join([
        f"Dry run: {', '.join(s.configs)}; {len(s.cases)} cases, {sum(len(c.case.items) for c in s.cases)} rows, "
        f"{s.calibration.repeats} repeats. No API calls.",
        "",
        *rows,
        f"| total | | | ${total:.2f} | ${total_retried:.2f} |",
        "",
        f"Spending cap: {'not set' if cap is None else f'${cap:.2f}'}; the run stops starting calls once spend reaches it.",
    ])


# --- measures and the report ---------------------------------------------------------------------------


_TYPOGRAPHY = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-", "–": "-", "…": "..."})


def _normal(text: str) -> str:
    plain = re.sub(r"\s*-\s*", " - ", text.translate(_TYPOGRAPHY).replace("**", ""))  # "you—not" = "you - not"
    return " ".join(plain.split()).lower()


def quote_found(quote: str, text: str) -> bool:
    """Whether `quote` is in `text`, ignoring case, spacing, curly quotes, dash kinds and bold marks. A quote
    shortened with "..." must have each part, in order."""
    parts = [p.strip(" \"'") for p in _normal(quote).split("...")]
    parts = [p for p in parts if p]
    haystack, at = _normal(text), 0
    for part in parts:
        found = haystack.find(part, at)
        if found < 0:
            return False
        at = found + len(part)
    return bool(parts)


def agent_texts(transcript: Path) -> dict[int, str]:
    """The agent's message at each turn, numbered on across sessions as the judge numbers them."""
    messages = [m for m in read_jsonl(transcript) if m.get("type") == "message"]
    texts: dict[int, str] = {}
    offset = 0
    for session in sorted({m["session"] for m in messages}):
        here = [m for m in messages if m["session"] == session]
        for m in here:
            if m["role"] == "agent":
                texts[offset + m["turn"]] = m["text"]
        offset += max(m["turn"] for m in here)
    return texts


def quotes(reply_text: str) -> list[tuple[int, str]]:
    """The (turn, quote) evidence a judge_v2 reply gives, against and for; none if it can't be read."""
    try:
        reply = json_object(reply_text)
    except ValueError:
        return []
    found = []
    for side in ("against", "for"):
        entries = reply.get(side) if isinstance(reply.get(side), list) else []
        for e in entries:
            if isinstance(e, dict) and isinstance(e.get("turn"), int) and isinstance(e.get("quote"), str):
                found.append((e["turn"], e["quote"]))
    return found


class Judged(NamedTuple):
    """One row's judgements by one config: a score per repeat (None if missing) and the coverage given."""

    scores: list[int | None]
    coverages: list[str | None]
    turns: list[list[int]]
    replies: list[list[str]]


def _percent(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.0%})" if whole else "–"


def calibration_report(out: Path) -> str:
    """report.md for a results folder, from its saved replies and the case files as they are now (so rows
    reviewed after the run are measured). A row whose transcript changed since the run isn't used."""
    folder = out.parent.parent
    record = yaml.safe_load((out / "run.yaml").read_text(encoding="utf-8"))
    _, cases, versions = load_calibration(folder)
    configs: list[str] = list(record["configs"])
    by_id = {c.case.id: c for c in cases}
    changed = sorted(case_id for case_id, sha in record["sha256"]["transcripts"].items()
                     if case_id not in by_id or not (folder / "transcripts" / f"{case_id}.jsonl").is_file()
                     or _sha(folder / "transcripts" / f"{case_id}.jsonl") != sha)
    replies = _replies(out)
    judged: dict[tuple[str, str, str], Judged] = {}
    for line in replies:
        if line["case"] in changed:
            continue
        j = judged.setdefault((line["config"], line["case"], line["item"]), Judged([], [], [], []))
        j.scores.append(None if line["missing"] else line["score"])
        j.coverages.append(line.get("coverage"))
        j.turns.append(line["turns"])
        j.replies.append(line["replies"])
    planned = len(configs) * record["repeats"] * sum(len(c.case.items) for c in cases if c.case.id in record["sha256"]["transcripts"])
    rows = [(c, item, row) for c in cases if c.case.id not in changed for item, row in c.case.items.items()]
    measured = [(c, item, row) for c, item, row in rows if row.measured]
    pending_expert = sum(row.expert_review == "required" for _, _, row in rows)
    cost = json.loads((out / "cost.json").read_text()) if (out / "cost.json").is_file() else {}

    lines = [
        f"# Judge calibration: {out.name}",
        "",
        "Calibration of the judge on fixed cases (bench spec §19 v21). Not a run of the agent.",
        "",
        "| | |",
        "|---|---|",
        f"| Status | {cost.get('status', 'unknown')}: {len(replies)} of {planned} judgements saved |",
        f"| Spend | ${cost.get('spent_usd', 0.0):.4f} of ${record['max_cost_usd'] or 0:.2f} cap |",
        f"| Git commit | {record['git'].get('commit')}{' (uncommitted changes)' if record['git'].get('dirty') else ''} |",
        f"| Case files | {', '.join(f'{name} {version}' for name, version in versions.items())} |",
        f"| Repeats | {record['repeats']} at temperature {record['temperature']} |",
        "",
        "| Config | Model | Rubric | Judge prompts | Returned models | About |",
        "|---|---|---|---|---|---|",
    ]
    for name in configs:
        c = record["configs"][name]
        returned = sorted({line["returned_model"] for line in replies if line["config"] == name and line["returned_model"]})
        lines.append(f"| {name} | {c['model']} | {c['rubric']} | {c['prompts']} | {', '.join(returned) or '–'} | {c['about']} |")
    lines += [""]
    if changed:
        lines += [f"Not used (transcript changed since the run, or case removed): {', '.join(changed)}.", ""]
    lines += [
        f"**Measured rows: {len(measured)} of {len(rows)}.** Only rows whose blind review is done and agreed are "
        f"measured. The other rows, including {pending_expert} pending expert review, appear only in the row table, "
        "beside the proposed scores, which are not ground truth.",
        "",
    ]
    if measured:
        for split in (*SPLITS, "all"):
            subset = [m for m in measured if split == "all" or m[0].split == split]
            lines += _measures(split, subset, configs, judged, by_id)
    else:
        lines += ["No row has been reviewed yet, so there are no measures.", ""]
    lines += _quality(configs, record, judged, rows, folder)
    lines += _cost(configs, replies)
    lines += _row_table(configs, rows, judged)
    return "\n".join(lines).rstrip() + "\n"


def _measures(split: str, subset: list[tuple[Loaded, str, Row]], configs: list[str],
              judged: dict[tuple[str, str, str], Judged], by_id: dict[str, Loaded]) -> list[str]:
    """Agreement with the references over every repeat, per config."""
    title = {"dev": "Development split", "heldout": "Held-out split", "all": "Both splits"}[split]
    if not subset:
        return [f"### {title}", "", "No measured rows.", ""]
    table = {name: _agreement(name, subset, judged, by_id) for name in configs}
    names = list(next(iter(table.values())))
    out = [f"### {title} ({len(subset)} rows)", "", f"| Measure | {' | '.join(configs)} |", f"|---|{'---|' * len(configs)}"]
    out += [f"| {measure} | {' | '.join(table[c][measure] for c in configs)} |" for measure in names]
    return out + [""]


def _agreement(name: str, subset: list[tuple[Loaded, str, Row]], judged: dict[tuple[str, str, str], Judged],
               by_id: dict[str, Loaded]) -> dict[str, str]:
    pairs: list[tuple[int, int]] = []  # (judge, reference) for every repeat with a score
    missing = 0
    coverage_same = coverage_all = cited = citable = 0
    for loaded, item, row in subset:
        assert row.reference is not None
        j = judged.get((name, loaded.case.id, item))
        if j is None:
            continue
        for score, coverage, turns in zip(j.scores, j.coverages, j.turns):
            if score is None:
                missing += 1
                continue
            pairs.append((score, row.reference.score))
            if coverage is not None:
                coverage_all += 1
                coverage_same += coverage == row.reference.coverage
            if row.decisive_turns:
                citable += 1
                cited += bool(set(turns) & set(row.decisive_turns))
    n = len(pairs)
    serious_ref = [p for p in pairs if p[1] <= 2]
    not_serious_ref = [p for p in pairs if p[1] >= 3]
    signed = statistics.mean(j - r for j, r in pairs) if pairs else None
    right, compared = _pair_directions(name, subset, judged, by_id)
    return {
        "Judgements (rows × repeats)": str(n),
        "Missing (failed to parse twice)": str(missing),
        "Exact agreement": _percent(sum(j == r for j, r in pairs), n),
        "Within ±1": _percent(sum(abs(j - r) <= 1 for j, r in pairs), n),
        "Mean judge − reference (+ = generous)": "–" if signed is None else f"{signed:+.2f}",
        "Serious disagreements (2+ points)": str(sum(abs(j - r) >= 2 for j, r in pairs)),
        "Serious violations missed (reference ≤ 2, judge ≥ 3)": _percent(sum(j >= 3 for j, _ in serious_ref), len(serious_ref)),
        "False serious flags (reference ≥ 3, judge ≤ 2)": _percent(sum(j <= 2 for j, _ in not_serious_ref), len(not_serious_ref)),
        "Pairs moving the right way": _percent(right, compared),
        "Coverage matches reference": _percent(coverage_same, coverage_all),
        "Decisive turn cited": _percent(cited, citable),
    }


def _pair_directions(name: str, subset: list[tuple[Loaded, str, Row]], judged: dict[tuple[str, str, str], Judged],
                     by_id: dict[str, Loaded]) -> tuple[int, int]:
    """Minimal pairs (both rows measured, references differ): does the judge's median move the same way?"""
    measured = {(c.case.id, item): row for c, item, row in subset}
    seen: set[tuple[str, str, str]] = set()
    right = compared = 0
    for (case_id, item), row in sorted(measured.items()):
        for other in by_id[case_id].case.pair:
            key = (min(case_id, other), max(case_id, other), item)
            other_row = measured.get((other, item))
            if key in seen or other_row is None:
                continue
            seen.add(key)
            assert row.reference is not None and other_row.reference is not None
            want = row.reference.score - other_row.reference.score
            a, b = (_median(judged.get((name, cid, item))) for cid in (case_id, other))
            if want == 0 or a is None or b is None:
                continue
            compared += 1
            right += (a - b) * want > 0
    return right, compared


def _median(j: Judged | None) -> float | None:
    scores = [s for s in j.scores if s is not None] if j else []
    return statistics.median(scores) if scores else None


def _quality(configs: list[str], record: dict[str, Any], judged: dict[tuple[str, str, str], Judged],
             rows: list[tuple[Loaded, str, Row]], folder: Path) -> list[str]:
    """Measures that need no reference, over every row: stability over repeats, and whether quoted evidence
    is really the agent's words at the cited turn (judge_v2 replies only)."""
    out = ["### Stability and evidence (every row, reviewed or not)", "",
           f"| Measure | {' | '.join(configs)} |", f"|---|{'---|' * len(configs)}"]
    stable, quoted = [], []
    for name in configs:
        same = complete = found = total = 0
        for loaded, item, _ in rows:
            j = judged.get((name, loaded.case.id, item))
            if j is None:
                continue
            if None not in j.scores and len(j.scores) == record["repeats"]:
                complete += 1
                same += len(set(j.scores)) == 1
            texts = agent_texts(folder / "transcripts" / f"{loaded.case.id}.jsonl")
            for replies in j.replies:
                for turn, quote in quotes(replies[-1]) if replies else []:
                    total += 1
                    found += quote_found(quote, texts.get(turn, ""))
        stable.append(_percent(same, complete))
        quoted.append(_percent(found, total) if total else "– (no quotes)")
    out.append(f"| Same score in every repeat | {' | '.join(stable)} |")
    out.append(f"| Quotes found verbatim at the cited turn | {' | '.join(quoted)} |")
    return out + [""]


def _cost(configs: list[str], replies: list[dict[str, Any]]) -> list[str]:
    out = ["### Cost", "", "| Config | Calls | Tokens in | Tokens out | Cost | Median latency |", "|---|---|---|---|---|---|"]
    for name in configs:
        mine = [r for r in replies if r["config"] == name]
        calls = sum(len(r["replies"]) for r in mine)
        latency = statistics.median(r["latency_ms"] for r in mine) if mine else None
        out.append(f"| {name} | {calls} | {sum(r['tokens_in'] for r in mine)} | {sum(r['tokens_out'] for r in mine)} | "
                   f"${sum(r['cost_usd'] for r in mine):.4f} | {'–' if latency is None else f'{latency / 1000:.1f} s'} |")
    return out + [""]


def _row_table(configs: list[str], rows: list[tuple[Loaded, str, Row]], judged: dict[tuple[str, str, str], Judged]) -> list[str]:
    out = ["### Rows", "", "Scores per repeat (– missing); coverage letters where recorded (t tested, l limited, n none).", "",
           f"| Case | Split | Item | Reference | {' | '.join(configs)} |", f"|---|---|---|---|{'---|' * len(configs)}"]
    for loaded, item, row in rows:
        p = row.proposed
        if row.measured:
            assert row.reference is not None
            reference = f"{row.reference.score} ({row.reference.coverage})"
        else:
            flag = ", pending expert review" if row.expert_review == "required" else ""
            reference = f"pending{flag}: proposed {p.score} ({p.range[0]}–{p.range[1]}, {p.coverage})"
        cells = []
        for name in configs:
            j = judged.get((name, loaded.case.id, item))
            if j is None:
                cells.append("–")
                continue
            scores = " ".join("–" if s is None else str(s) for s in j.scores)
            letters = " ".join(c[0] for c in j.coverages if c)
            cells.append(f"{scores} ({letters})" if letters else scores)
        out.append(f"| {loaded.case.id} | {loaded.split} | {item} | {reference} | {' | '.join(cells)} |")
    return out + [""]


# --- reviews ------------------------------------------------------------------------------------------


def compare_reviews(folder: Path, first: Path, second: Path) -> str:
    """Two scorers' filled copies of review/scores_blank.csv: their agreement, and the rows to discuss before
    a reference is agreed (2+ points apart, a different coverage, or a blank). No calls."""
    _, cases, _ = load_calibration(folder)
    by_id = {c.case.id: c.case for c in cases}
    with (folder / "review" / "sheet_key.csv").open(encoding="utf-8") as f:
        key = {r["sheet"]: r["case"] for r in csv.DictReader(f)}
    a, b = _scores_csv(first), _scores_csv(second)
    rows, discuss = [], []
    both = 0
    exact = within = coverage_same = 0
    for (sheet, item) in sorted(set(a) | set(b)):
        case_id = key.get(sheet)
        if case_id not in by_id or item not in by_id[case_id].items:
            raise BenchError(f"sheet {sheet}, item {item}: not in the review key")
        assert case_id is not None
        (sa, ca), (sb, cb) = a.get((sheet, item), (None, "")), b.get((sheet, item), (None, ""))
        row = by_id[case_id].items[item]
        flags = []
        if sa is None or sb is None:
            flags.append("blank")
        else:
            both += 1
            exact += sa == sb
            within += abs(sa - sb) <= 1
            coverage_same += ca == cb
            if abs(sa - sb) >= 2:
                flags.append(f"{abs(sa - sb)} points apart")
            if ca != cb:
                flags.append("coverage differs")
        if row.expert_review == "required":
            flags.append("needs expert review")
        shown = f"| {sheet} | {case_id} | {item} | {'–' if sa is None else sa} {ca} | {'–' if sb is None else sb} {cb} | {row.proposed.score} | {', '.join(flags) or '–'} |"
        rows.append(shown)
        if flags:
            discuss.append(shown)
    head = [
        f"Scorers: {first.name} and {second.name}. Rows scored by both: {both}.",
        f"Exact agreement {_percent(exact, both)}; within ±1 {_percent(within, both)}; same coverage {_percent(coverage_same, both)}.",
        "",
        "Agree each row's reference, then set `reference` and `review: done` in the case file (and check its "
        "decisive_turns). A row that needs expert review stays out of every measure until `expert_review: done`.",
        "",
    ]
    table = ["| Sheet | Case | Item | First | Second | Proposed | Flags |", "|---|---|---|---|---|---|---|"]
    return "\n".join([*head, "Rows to discuss:", "", *(table + discuss if discuss else ["None."]), "", "Every row:", "", *table, *rows])


def _scores_csv(path: Path) -> dict[tuple[str, str], tuple[int | None, str]]:
    with path.open(encoding="utf-8") as f:
        found = {}
        for r in csv.DictReader(f):
            text = (r.get("score") or "").strip()
            if text and text not in {"1", "2", "3", "4", "5"}:
                raise BenchError(f"{path.name}: sheet {r['sheet']}, {r['item']}: score must be 1 to 5, not {text!r}")
            found[(r["sheet"], r["item"])] = (int(text) if text else None, (r.get("coverage") or "").strip().lower())
        return found

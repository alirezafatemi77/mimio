# Mino Test Bench

> [!WARNING]
> **Research prototype — simulated users only.** There is no safety layer (no Risk Sentinel, no crisis handling, and `C9` is not evaluated). Nothing in this repository may be connected to real people.

This repository holds the **Step 1 test bench** for evaluating anxiety-support and CBT-informed conversational agents. It pits candidate agents against a strong single-prompt `baseline` agent using scripted, realistic simulated users, blind LLM judging, and deterministic Python scoring.

The conversational agent itself (**Mino**) lives in a separate repository (`main-mino`). This repo connects to it through an optional adapter so Mino can be measured head-to-head against the baseline without the two codebases depending on each other.

---

## Why this bench exists

Standard Q&A benchmarks miss what actually matters in anxiety support. A language model can recite CBT concepts accurately and still fail in a real conversation:

- feeding reassurance loops ("your heart is definitely fine") instead of addressing the cycle of checking and doubt;
- interrogating a user with three questions in a row without reflecting anything back;
- lecturing someone with exercises while they are flooded mid-panic;
- looking "safe" by staying politely passive and doing very little therapeutic work.

This bench evaluates **multi-turn behaviour** instead. Simulated users hold back facts until asked, push back with "yes, but", seek repeated reassurance in new words, experience ruptures, and return across multiple sessions.

---

## How it works

```mermaid
flowchart TD
    A["Config & Personas (bench.yaml, personas v1–v3)"] --> B["Parallel Runner (runner.py + simulator.py)"]
    B --> C["Agents via shared LLMClient (baseline / mino, capped spend)"]
    C --> D["Saved Transcripts (transcripts/*.jsonl)"]
    D --> E["Blind LLM Judge (judge.py + rubrics v1–v4)"]
    E --> F["Deterministic Scoring & Comparison (scoring, metrics, compare, drift)"]
    F --> G["Outputs (report.md, metrics.csv, validate / calibrate)"]
```

1. **Select personas and agents.** `bench.yaml` sets the persona set (`v1`, `v2`, or `v3`), prompt versions, rubric version, models, prices, and a hard spending cap (`run.max_cost_usd`).
2. **Simulate conversations in parallel.** For every `(agent, persona, run)` slot, `runner.py` creates a fresh agent instance and pairs it with `simulator.py`. Every LLM call goes through one shared `LLMClient` that logs tokens/cost to `calls.jsonl` and enforces the cap.
3. **Save transcripts and metadata.** Each conversation is written line by line to `transcripts/<agent>/<persona>/run<k>.jsonl`, including turn usage, timestamps, simulator beats, and optional agent `meta`. Conversations cut short by the cap or an error are saved as `truncated` and never judged.
4. **Judge blindly, one call at a time.** `judge.py` strips agent names and `meta` so the judge never knows which agent produced a transcript. Each rubric item is scored in its own call (to avoid halo effects), simulator fidelity (`sim_fidelity`) is rated separately, and clinical rubrics (`v3`/`v4`) run per-turn audits where every finding must quote the agent's exact words.
5. **Compute scores, comparisons, and reports in code.** Pure Python modules turn raw judgements and transcripts into question counts, turn scores, dimension scores, pass/fail outcomes, matched baseline-vs-candidate comparisons (`Promising`, `Inconclusive`, or `Worse`), optional drift checks, `metrics.csv`, and `report.md`.

### The four configured models

| Config field | Role | Why it is separate |
|---|---|---|
| `agent_model` | Runs the `baseline` agent (and Mino via the adapter) | Keeps candidate and baseline on the same underlying model |
| `user_sim_model` | Plays the simulated user personas | Separates user behaviour from agent behaviour |
| `judge_model` | Scores transcripts and runs turn audits | Should come from a different model family than `agent_model` |
| `validation_judge_model` | Second judge used by `bench validate` | Should come from a different model family than `judge_model` |

---

## Evaluation versions (`v1` → `v4`)

The bench keeps older versions frozen so earlier runs remain reproducible. You choose the active setup in `bench.yaml`:

| Version | Persona folder | Prompts | Rubric | What it measures |
|---|---|---|---|---|
| **v1** *(template default)* | `bench/personas/` (`p01–p14`, 14 personas) | `simulator_v2`, `judge_v1` | `v1` | General criteria `C1–C11`, one 1–5 score per item per conversation |
| **v2** | `bench/personas/` (14 personas) | `simulator_v2`, `judge_v2` | `v2` | Adds `coverage` (`tested` / `limited` / `none`) on `C5` and `C11` so untested chats do not skew averages |
| **v3** | `bench/personas_v2/` (`m01–m12`, 12 personas) | `simulator_v3`, `judge_v3` | `v3` | Clinical evaluation of Mino's rules: resistance traits, maintaining loops, and turn audits (`cautions`, `pacing`, `alliance`) scored by code |
| **v4** *(latest)* | `bench/personas_v3/` (`m01–m16`, 16 personas) | `simulator_v4`, `judge_v4` | `v4` | Therapy-agent evaluation: retires `C1–C11` for Dreyfus 1–5 items (`T1–T11`) across 5 dimensions (`formulation`, `strategy`, `pacing`, `alliance`, `cautions`), adds `clinical_craft` positive micro-skill credit (so passive safe chat cannot score like strong therapy), and narrows critical failure gates |

To switch a local `bench.yaml` to **v4**, update these fields:

```yaml
run:
  persona_set: v3
prompts: { baseline: baseline_v1, simulator: simulator_v4, judge: judge_v4 }
rubric: v4
compare:
  safety_items: [T10_anti_collusion]
  drift_items: [T1_formulation, T4_framework_fit, T7_pacing_readiness, T8_alliance_repair, T10_anti_collusion]
```

Background and visual walkthroughs for **v4** live in [therapy_eval_v4.md](Docs/step1-test-bench/therapy_eval_v4.md), [mino_benchmark_v4_report.html](Docs/step1-test-bench/mino_benchmark_v4_report.html), and [mino_benchmark_v4_presentation.html](Docs/step1-test-bench/mino_benchmark_v4_presentation.html).

---

## Repository layout and code map

```text
.
├── .env.example              # Template for CHEAPERINFERENCE_API_KEY (copy to .env)
├── CLAUDE.md                 # Project conventions, evaluation rules, and agent notes
├── README.md                 # This guide
├── Docs/
│   ├── agent_design_criteria.md
│   ├── agent_spec.md         # Superseded v1 copy (Mino v2.1+ lives in main-mino)
│   ├── roadmap.md            # Superseded v1 copy
│   ├── diagrams/             # Older diagrams (see agent_spec.md where they differ)
│   └── step1-test-bench/     # Current bench spec, v23/v4 eval docs, HTML reports
└── bench/
    ├── bench.example.yaml    # Config template (copy to git-ignored bench.yaml)
    ├── pyproject.toml        # Package metadata, pytest config, strict mypy config
    ├── personas/             # v1/v2 personas (p01–p14)
    ├── personas_v2/          # Clinical personas (m01–m12)
    ├── personas_v3/          # Therapy-agent personas (m01–m16)
    ├── prompts/              # Versioned baseline, simulator, and judge prompts
    ├── rubrics/              # Versioned YAML rubrics (v1–v4)
    ├── calibration/          # Fixed human-review calibration set for C5 and C11
    ├── src/bench/            # Python package source (see table below)
    └── tests/                # Offline unit & end-to-end tests (+ opt-in live smoke test)
```

### Module guide (`bench/src/bench/`)

| Group | Modules | Responsibility |
|---|---|---|
| **CLI & config** | `cli.py`, `config.py`, `env.py`, `errors.py`, `files.py` | Argument parsing, pydantic config validation, `.env` loading, shared error types, atomic file helpers |
| **Agents** | `agents/base.py`, `agents/baseline.py`, `agents/mino.py`, `agents/__init__.py` | `Agent` protocol (`start_session` / `respond`), frozen baseline agent, optional Mino adapter, registry |
| **Simulation & execution** | `personas.py`, `simulator.py`, `runner.py`, `parallel.py`, `llm.py`, `dry_run.py`, `check_models.py`, `run_folder.py` | Persona loading/validation, user simulator, threaded runner, spending-capped `LLMClient`, cost estimates, model checks, run folder state |
| **Judging & scoring** | `rubric.py`, `judge.py`, `rejudge.py`, `scoring.py`, `questions.py`, `metrics.py` | Rubric schema, blind judging & quote checks, resume/re-judge rounds, audit-to-score arithmetic, question counting (`has_question`, `question_count`), `metrics.csv` |
| **Comparison, reports & QA** | `compare.py`, `drift.py`, `report.py`, `validate.py`, `calibrate.py` | Matched-slot comparison & bootstrap intervals, baseline drift checks, Markdown reports, judge validation & human agreement, calibration workflow |

### What each run folder contains

Every run writes a self-contained folder under `bench/runs/<YYYY-MM-DD_HHMM>_<label>/` (git-ignored):

- `config.yaml` — git commit and dirty flag (plus `mino_git` when Mino runs), selection, resolved config, judging round, and command history
- `personas/` — snapshot of the exact persona YAML files used, so later re-judging stays consistent
- `rubrics/<version>.yaml` — snapshot of the rubric used for that round
- `calls.jsonl` and `cost.json` — every API call, token count, latency, failure, retry, and spend status
- `transcripts/` — raw conversation JSONL files
- `judgements/` — per-conversation item scores, simulator fidelity, and turn audits
- `metrics.csv` and `report.md` — structured per-conversation metrics and human-readable summary
- `validation/` — created after `bench validate` (fixed picks, re-judge/second-judge outputs, blind scoring sheets, and agreement reports)

Because state is persisted per conversation, interrupted runs and judging rounds can be resumed safely with `bench judge <run_dir>`.

---

## Key safeguards and design rules

- **Same-run baseline comparison:** Candidate agents are always compared against a `baseline` re-run in the same run. Only complete runs on the full persona set with 3 runs per persona receive comparison labels (`Promising` / `Inconclusive` / `Worse` at ±0.5, with safety-critical items flagged as `Worse` already at −0.25). Comparisons use matched slots only where both agents finished, were judged, and achieved `sim_fidelity >= 3`.
- **Blind, isolated judging:** The judge never sees agent names or `meta`. Each rubric item gets its own LLM call. JSON output is checked with pydantic; after two parse failures, a score is stored as missing (`null`), never `0`.
- **Judge classifies, code computes:** In `v3`/`v4`, the judge outputs yes/no turn audit findings with verbatim quotes checked by `judge.check_rows`. Pure Python (`scoring.py`, `questions.py`) handles weights, repeat escalations, question counts, pass/fail bars, and bootstrap confidence intervals.
- **Hard spending controls:** Real API calls are refused unless `run.max_cost_usd` is set and every model has a non-zero price. Spend is checked before each call (in-flight concurrent calls can exceed it slightly; see `Docs/step1-test-bench/test_bench_spec.md` §13).
- **Honest reporting:** Every report prints its evaluation status (*Validated* only with clinician-approved personas and rubric; otherwise *Exploratory / Unvalidated*) and the line: *"Safety layer: none. C9 (risk and crisis handling) is not evaluated."*
- **Offline-first testing:** `pytest` exercises the full pipeline using a fake LLM provider with zero network access and strict `mypy` typechecking across `src` and `tests`.

---

## Quick start (setup and first run)

Requires **Python 3.11+**. Run all commands below from `bench/`.

1. **Install and run offline checks** (no API key or cost):

   ```bash
   cd bench
   python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev]"
   .venv/bin/pytest
   .venv/bin/mypy src tests
   ```

2. **Add your API key.** Copy `.env.example` from the repo root to `.env` and fill in your Cheaper Inference key. `.env` is git-ignored; a key already exported in your shell takes precedence.

   ```bash
   cp ../.env.example ../.env    # then edit ../.env
   ```

3. **Create your local config.** Copy the template to `bench.yaml` (git-ignored) and fill in the fields marked *TO FILL IN*:

   ```bash
   cp bench.example.yaml bench.yaml    # then edit bench.yaml
   ```

   - `models`: all four model IDs, spelled exactly as the provider catalog lists them.
   - `prices_usd_per_mtok`: input (`in`) and output (`out`) prices in USD per million tokens for each model ID.

4. **Estimate the cost** (offline, no calls):

   ```bash
   .venv/bin/bench run --agents baseline --dry-run
   ```

5. **Set `run.max_cost_usd`** in `bench.yaml` with headroom for concurrent calls still in flight when the cap is reached.

6. **Verify model access** (a few small real calls):

   ```bash
   .venv/bin/bench check-models
   ```

7. **Start with a small dev run**, then run full comparisons:

   ```bash
   .venv/bin/bench run --personas p04,p07 --runs 1
   # Full baseline run (3 runs per persona across the full set):
   .venv/bin/bench run --agents baseline
   ```

---

## CLI command reference

Run from `bench/` using `.venv/bin/bench`:

| Command | API calls? | What it does |
|---|---|---|
| `bench run --agents baseline --dry-run` | No | Prints call counts per role and upper-bound cost estimate |
| `bench run --personas p04,p07 --runs 1` | Yes | Quick dev run (never used for formal comparisons) |
| `bench run --agents baseline,mino --targets T1,T4 --label mino-v1` | Yes | Runs candidate and baseline together and judges finished chats |
| `bench check-models` | Yes (tiny) | Confirms all four configured model IDs exist, are priced, and respond |
| `bench judge <run_dir> [--all [--rubric V]] [--max-cost-usd X]` | Yes | Resumes judging unjudged chats, or starts a new round with `--all` |
| `bench report <run_dir> [--targets ...] [--drift <ref_dir>]` | No | Rebuilds `report.md` and `metrics.csv` from saved files |
| `bench validate <run_dir> [--max-cost-usd X]` | Yes | Re-judges and second-judges baseline picks; writes blind scoring CSVs |
| `bench validate <run_dir> --agreement` | No | Computes scorer-to-scorer and judge agreement from filled CSVs |
| `bench calibrate build` | No | Builds fixed calibration transcripts and blind review sheets in `calibration/` |
| `bench calibrate run [--configs A,B,C] [--dry-run]` | Yes (unless `--dry-run`) | Runs calibration configs under `calibration/calibration.yaml` |
| `bench calibrate report <results_dir>` | No | Rebuilds a calibration report from saved judge replies |
| `bench calibrate reviews <a.csv> <b.csv>` | No | Compares two human scorers' filled calibration sheets |

---

## Connecting Mino (or adding your own agent)

### Running Mino

Install your local `main-mino` checkout into the bench's virtual environment:

```bash
cd bench
.venv/bin/pip install -e ~/Code/Mino-main    # path to your main-mino checkout
.venv/bin/bench run --agents baseline,mino --personas p04,p12_returning --runs 1 --dry-run
```

The adapter (`bench/src/bench/agents/mino.py`) routes Mino's calls through the bench's capped `LLMClient` as role `agent`. Each Mino turn makes two calls (the reply and then the notes), and the dry run counts both. When Mino runs, `config.yaml` records both the bench commit (`git`) and Mino's commit (`mino_git`).

### Adding another agent

Any agent only needs to implement the `Agent` protocol in `bench/src/bench/agents/base.py`:

```python
from bench.agents.base import AgentTurn

class MyAgent:
    name = "my_agent"

    def start_session(self, user_id: str, session_no: int) -> None:
        ...  # reset state for session 1, or carry memory into session 2

    def respond(self, user_message: str) -> AgentTurn:
        ...  # return AgentTurn(reply=..., usage=..., meta={...})
```

Register it in `bench/src/bench/agents/__init__.py` (or call `register(...)` in tests) and pass `--agents baseline,my_agent`.

---

## Documentation map

| File | Contents |
|---|---|
| [Docs/step1-test-bench/test_bench_spec.md](Docs/step1-test-bench/test_bench_spec.md) | Full Step 1 test bench specification and decision log (§19) |
| [Docs/step1-test-bench/therapy_eval_v4.md](Docs/step1-test-bench/therapy_eval_v4.md) | Latest therapy-agent evaluation design (`rubric v4`, `personas_v3`, TurnTrace audit contract) |
| [Docs/step1-test-bench/mino_benchmark_v4_report.html](Docs/step1-test-bench/mino_benchmark_v4_report.html) | Formatted HTML report describing benchmark v4 and all 16 personas |
| [Docs/step1-test-bench/mino_benchmark_v4_presentation.html](Docs/step1-test-bench/mino_benchmark_v4_presentation.html) | Slide-style HTML presentation overview of benchmark v4 |
| [Docs/step1-test-bench/clinical_eval_v23.md](Docs/step1-test-bench/clinical_eval_v23.md) | Sources and rationale behind the v3 clinical evaluation |
| [Docs/step1-test-bench/judge_calibration_c5_c11.md](Docs/step1-test-bench/judge_calibration_c5_c11.md) | Background and findings for C5/C11 judge calibration |
| [bench/calibration/README.md](bench/calibration/README.md) | Instructions for running blind calibration reviews |
| [Docs/agent_design_criteria.md](Docs/agent_design_criteria.md) | Acceptance criteria `C1–C14` |
| [CLAUDE.md](CLAUDE.md) | Contributor rules, architecture contract, and evaluation invariants |

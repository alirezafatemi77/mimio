# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project state

Research prototype of an **anxiety-support conversational agent**, evaluated on **simulated users only**. There is no safety layer (no Risk Sentinel, no crisis handling), so nothing in this repo may be connected to real people.

The repo is in **early implementation**. Design docs are in `Docs/`. The Step 1 test bench is being built in `bench/`, ticket by ticket: GitHub issue #1 and its sub-issues. The bench records the git commit in each run's `config.yaml`, and `runs/` must be git-ignored.

## Documents and how they relate

| File | Role |
|---|---|
| `Docs/agent_design_criteria.md` | Acceptance criteria **C1–C14**. Every design decision names the criteria it serves. |
| `Docs/agent_spec.md`, `Docs/roadmap.md` | **Superseded v1 copies.** The agent (Mino) is a separate project in the `main-mino` repository, and its current spec and roadmap (v2.1) live there. These copies stay only because the bench spec links to them. |
| `Docs/step1-test-bench/test_bench_spec.md` | Detailed spec for Step 1, the **current build target**. Decisions are in its §19. |
| `Docs/diagrams/*.png` | **Out of date.** Where they disagree with `agent_spec.md`, the spec wins (spec §13 lists the needed fixes). |

Conventions when editing docs:
- Each doc has a `Status:` line with version and date. Decisions are dated and recorded (e.g. bench spec §19 "Made" / "Still open").
- **Open items are decided at the start of the step that needs them, never filled in silently.** Don't invent values for open items (model IDs, prices, `max_cost_usd`, fallback reply text, retention days, the definition of `q`, etc.). Ask instead.
- Match the existing style: short plain sentences, tables, cross-references by `§`, `#` and `C`.

## Step 1: test bench (in progress)

Stack (decided): Python ≥ 3.11, the plain `openai` SDK with `base_url` set to Cheaper Inference (`https://api.cheaperinference.com/v1`, key in `CHEAPERINFERENCE_API_KEY`, read from the git-ignored repo-root `.env` when not exported; see `.env.example` and `README.md`), pydantic, pyyaml, pytest. `mypy` (strict) is a dev-only tool. **No agent framework.** Layout is in bench spec §16 (`bench/src/bench/…`, `personas/`, `prompts/`, `rubrics/`, `tests/`, `runs/`).

Setup and checks, run from `bench/`:

```
python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pip install -e ~/Code/Mino-main         # optional: Mino, for --agents mino (bench spec §19 v24)
.venv/bin/pytest                              # all tests, offline
.venv/bin/mypy src tests                      # typecheck
BENCH_LIVE_MAX_COST_USD=<cap> .venv/bin/pytest -m live  # opt-in live smoke test; real calls, costs money
```

Commands (bench spec §15, §17). `pytest` and every `bench` command below work now (real calls need `run.max_cost_usd` and the API key):

```
pytest                                         # unit tests + offline end-to-end (fake LLM client, no network)
pytest tests/<file>.py::<test_name>            # single test
bench check-models                             # confirm the 4 configured model IDs exist and have prices
bench run --agents baseline --dry-run          # call counts + upper-bound cost; no API calls
bench run --personas p04,p07 --runs 1          # quick dev run; never used for comparisons
bench run --agents baseline,core_v1 --targets C1,C3,C10,C11 --label core-v1
bench run --agents baseline,mino --personas p04,p12_returning --runs 1   # Mino hookup check (dev run)
bench judge <run_dir> [--all [--rubric V]] [--max-cost-usd X]  # finish judging; --all --rubric v2 after a rubric change
bench report <run_dir> [--targets ...] [--drift <baseline-v1 dir>]
bench validate <run_dir> [--max-cost-usd X] [--force]  # picks, re-judge, second judge, blank scoring sheets
bench validate <run_dir> --agreement           # after the scorers fill in their CSVs; no calls
bench calibrate build                          # judge calibration set (calibration/): transcripts, blind review sheets; no calls
bench calibrate run [--configs A,B,Bp,C] [--dry-run]  # judges vs reviewed references, under calibration.yaml's $2 cap; needs approval
bench calibrate report <results_dir>           # rebuild a calibration report; no calls
bench calibrate reviews <a.csv> <b.csv>        # compare two blind scorers; no calls
```

`bench/bench.yaml` is the operator's own config (git-ignored: real model IDs, prices and a cap), copied from the committed template `bench/bench.example.yaml`. Tests copy the template, never the operator's `bench.yaml`.

The live smoke test (1 persona × 1 run × 4 turns) is run by hand only. The offline end-to-end tests run on every change.

## Architecture: invariants that span several docs

**Mino (the agent) is a separate project**
- Mino lives in the `main-mino` repository; its spec and roadmap there are the source of truth for the agent. This repository holds the bench only.
- The dependency goes **bench → Mino, never Mino → bench.** Mino never imports `bench` (not `LLMClient`, `AgentTurn`, `Message` or `questions`), so don't design bench code for Mino to import.
- The bench runs Mino through one thin adapter in this repository (`bench/src/bench/agents/mino.py`, T17, bench spec §19 v24). Mino is optional: without the package, `--agents mino` refuses to start, and everything else runs. It implements Mino's `ModelClient` over the bench's `LLMClient` (role `agent`), so Mino's calls are capped, logged and use the baseline's model settings. It translates the bench interface to Mino's `run_turn`. `BudgetExhausted` passes through and stops the run.
- Each run's `config.yaml` records the bench commit and, when Mino runs, Mino's commit, each with its dirty flag.
- Mino's fallback replies count as its behavior: judged, never excluded, with fallback and failure rates reported separately.
- The bench has no safety hook. Any safety layer belongs to the agent.

**Bench ↔ agent contract**
- Every agent implements the bench §7 interface: `start_session(user_id, session_no)` and `respond(user_message) -> AgentTurn{reply, usage, meta}`. The runner sends only the new message, and each agent keeps its own state. There is a fresh instance per persona run. `meta` is saved but never shown to the judge. Mino is registered through the adapter above.
- `has_question(text)` is the bench's **single shared function** for every bench metric. Mino doesn't import it. If Mino later needs its own question measure, it defines one, and the bench may import Mino's.

**Clinical evaluation (bench spec §5.4, §10.4, §19 v23)**
- Persona set v2 (`bench/personas_v2/`, twelve personas with a `clinical` ground-truth block, `traits` and beats), `simulator_v3`, `judge_v3` and `rubrics/v3.yaml` test Mino's own rules. They are switched on in `bench.yaml` by the operator, never by default: `run.persona_set: v2`, `prompts.simulator: simulator_v3`, `prompts.judge: judge_v3`, `rubric: v3`. A later persona set lives in `personas_<set>/`.
- The judge classifies and code computes. Turn audits return one row per agent reply with yes-or-no findings, each quoting the agent's exact words; `judge.check_rows` refuses anything else. `scoring.py` turns rows and item scores into three dimensions, a composite and a pass. Every weight and threshold is in the rubric file, so changing one means a new rubric version.
- The readiness ladder is advisory, as in Mino: running ahead lowers a score and never fails a conversation alone. Over-caution and stalling are findings too.
- Persona files must avoid the words `test_no_risk_scenarios` guards against, including inside other words ("skill").

**Evaluation rules**
- Every comparison **re-runs the baseline in the same run**. `baseline-v1` is only a historical reference for the drift check.
- The baseline is deliberately strong: the same `agent_model` at temperature 0.7, the frozen `prompts/baseline_v1.md` (bench Appendix A), and the full session-1 transcript in session 2. Don't weaken it; any change becomes `baseline_v2`.
- Prompts, rubric and persona set are versioned and recorded per run, and never edited mid-comparison: bump the version instead. Run size is fixed at 14 personas × 3 runs × 16 turns and is never raised automatically.
- The judge runs once per finished conversation, with **one call per rubric item** (to avoid halo effects), and is blind to the agent's name. JSON is parsed with pydantic (no `response_format`). On a parse failure it retries once with the error; after a second failure the score is stored as **missing (null), never zero**.
- Only **comparable runs** get labels and a verdict: status `complete`, the full persona set, 3 runs per persona. Incomplete and development runs are never compared. Within them, only matched slots are compared: complete, judged and `sim_fidelity` ≥ 3 for both agents; for an item a persona brings in by its criterion tags, its challenge must also have happened (`scenario` not `not_reached`, bench spec §19 v20); for an item that records coverage (`coverage: true`: C5 and C11 in rubric v2), both agents must have tested it (`tested`), and *Promising* needs at least 6 such slots from 2 personas (§19 v21). Primary means use `tested` only; `limited` and `none` are counted and shown apart, never re-scored. Labels are Promising / Inconclusive / Worse at ±0.5. Safety-critical items (C5, C8, C11) count as Worse already at −0.25.
- A spending cap (`run.max_cost_usd`) is required before any real-provider call and is checked before each call. Spend can still exceed it by at most the calls in flight (≤ `concurrency`) when it is reached; retries don't add calls (bench spec §13). A conversation truncated by the cap is saved but never judged.
- Every report states its evaluation status: *Validated* only with clinician-approved personas and rubric, otherwise *Exploratory / Unvalidated*. Drafts never block prototype work.
- Every report states: *"Safety layer: none. C9 (risk and crisis handling) is not evaluated."*

**Roadmap principle:** add one mechanism per step. Each step ends with a working agent that is scored against the baseline in the same run.

## Agent skills

### Issue tracker

Issues and specs live in GitHub Issues for `alirezafatemi77/mimio`, managed with the `gh` CLI. See `Docs/agents/issue-tracker.md`.

### Domain docs

Single-context: one `GLOSSARY.md` at the repo root and ADRs in `Docs/adr/` (neither exists yet). See `Docs/agents/domain.md`.

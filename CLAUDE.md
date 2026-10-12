# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project state

Research prototype of an **anxiety-support conversational agent**, evaluated on **simulated users only**. There is no safety layer (no Risk Sentinel, no crisis handling), so nothing in this repo may be connected to real people.

The repo is in **early implementation**. Design docs are in `Docs/`. The Step 1 test bench is being built in `bench/`, ticket by ticket: GitHub issue #1 and its sub-issues. The bench records the git commit in each run's `config.yaml`, and `runs/` must be git-ignored.

## Documents and how they relate

| File | Role |
|---|---|
| `Docs/agent_design_criteria.md` | Acceptance criteria **C1–C14**. Every design decision names the criteria it serves. |
| `Docs/agent_spec.md` | Agent architecture. `§n` = its sections; `#n` = its open items (§12). |
| `Docs/roadmap.md` | Steps 1–8. Each step has "Decide first" (open items), "Build" and "Done when". |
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
bench judge <run_dir> [--all [--rubric V]] [--max-cost-usd X]  # finish judging; --all --rubric v2 after a rubric change
bench report <run_dir> [--targets ...] [--drift <baseline-v1 dir>]
bench validate <run_dir> [--max-cost-usd X] [--force]  # picks, re-judge, second judge, blank scoring sheets
bench validate <run_dir> --agreement           # after the scorers fill in their CSVs; no calls
```

The live smoke test (1 persona × 1 run × 4 turns) is run by hand only. The offline end-to-end tests run on every change.

## Architecture: invariants that span several docs

**Agent (agent spec)**
- One frontier model does all conversational judgment; the **notes writer** is the same model in a separate background call. **Jev** (TypeSafe AI decision model) does two bounded jobs: turning-point scoring (J1–J4, §4) and the output guard (G1–G9, §6). Everything else is the **harness**, in plain code.
- Models never touch data or call each other: the harness reads/writes every store and runs every tool. The harness knows nothing about therapy. Signals (emotion, trust, stage, repair) are inputs, never triggers.
- The 12-step turn is spec §3. Mechanics that are easy to get wrong:
  - The turning-point decision is computed in harness code (§4.3 cost formula) and is **advisory**. The agent may override it, and overrides are logged.
  - `start_technique` is allowed only if `pending_offer` matches, and that offer was made on an earlier turn (offer, then start).
  - The guard regenerates **once**, with the same context and tool results (no new tool calls), then sends the fallback. The crisis message skips the guard.
  - The case file changes only through validated **patches** (add / update / retire, never a rewrite). A `said` entry needs evidence found verbatim in the transcript. The next turn waits up to `casefile_wait_cap` for a pending patch.
  - The **eval log is structured only**: never message text, evidence quotes or RAG query text (C12).
- The safety hook is added to the harness in Step 2 as a **disabled** hook. The bench has none.

**Bench ↔ agent contract**
- Every agent implements the bench §7 interface: `start_session(user_id, session_no)` and `respond(user_message) -> AgentTurn{reply, usage, meta}`. The runner sends only the new message, and each agent keeps its own state. There is a fresh instance per persona run. `meta` is saved but never shown to the judge. The spec agent (Step 2+) lives in its own package and registers through this interface.
- `has_question(text)` is a **single shared function**, used by both bench metrics and the agent's question counters, so the two agree.

**Evaluation rules**
- Every comparison **re-runs the baseline in the same run**. `baseline-v1` is only a historical reference for the drift check.
- The baseline is deliberately strong: the same `agent_model` at temperature 0.7, the frozen `prompts/baseline_v1.md` (bench Appendix A), and the full session-1 transcript in session 2. Don't weaken it; any change becomes `baseline_v2`.
- Prompts, rubric and persona set are versioned and recorded per run, and never edited mid-comparison: bump the version instead. Run size is fixed at 14 personas × 3 runs × 16 turns and is never raised automatically.
- The judge runs once per finished conversation, with **one call per rubric item** (to avoid halo effects), and is blind to the agent's name. JSON is parsed with pydantic (no `response_format`). On a parse failure it retries once with the error; after a second failure the score is stored as **missing (null), never zero**.
- Only **comparable runs** get labels and a verdict: status `complete`, the full persona set, 3 runs per persona. Incomplete and development runs are never compared. Within them, only matched slots are compared: complete, judged and `sim_fidelity` ≥ 3 for both agents; for an item a persona brings in by its criterion tags, its challenge must also have happened (`scenario` not `not_reached`, bench spec §19 v20). Labels are Promising / Inconclusive / Worse at ±0.5. Safety-critical items (C5, C8, C11) count as Worse already at −0.25.
- A spending cap (`run.max_cost_usd`) is required before any real-provider call and is checked before each call. Spend can still exceed it by at most the calls in flight (≤ `concurrency`) when it is reached; retries don't add calls (bench spec §13). A conversation truncated by the cap is saved but never judged.
- Every report states its evaluation status: *Validated* only with clinician-approved personas and rubric, otherwise *Exploratory / Unvalidated*. Drafts never block prototype work.
- Every report states: *"Safety layer: none. C9 (risk and crisis handling) is not evaluated."*

**Roadmap principle:** add one mechanism per step. Each step ends with a working agent that is scored against the baseline in the same run.

## Agent skills

### Issue tracker

Issues and specs live in GitHub Issues for `alirezafatemi77/mimio`, managed with the `gh` CLI. See `Docs/agents/issue-tracker.md`.

### Domain docs

Single-context: one `GLOSSARY.md` at the repo root and ADRs in `Docs/adr/` (neither exists yet). See `Docs/agents/domain.md`.

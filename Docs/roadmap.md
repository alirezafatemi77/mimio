# Health Agent — Development Roadmap

> **Superseded.** This is the v1 copy of the roadmap. The agent, Mino, is a separate project, and its current roadmap (v2.1) is `Docs/roadmap.md` in the `main-mino` repository. This copy stays only because the bench spec links to it. Don't build from it.

**Status:** v1 (2026-10-11)
**Builds:** [`agent_spec.md`](agent_spec.md) v1. Section numbers (§) and open-item numbers (#) refer to that file.
**End point:** a prototype that implements the full spec and is evaluated on **simulated users only**. No real users.
**Diagram:** "Health Agent: Development roadmap" on the [FigJam board](https://www.figma.com/board/MsLTSr3lJCQJdhQELpBwi7).

---

## Assumptions

- **One person, part-time.** Taken as about 2 days a week. All durations are rough and assume this pace.
- **There is no safety layer, and none is built in this roadmap** (Risk Sentinel, fixed crisis message, risk constraint). The code leaves a disabled hook for it, connected over HTTP when it exists. Without it, nothing here may be used with real people.
- **Jev access is available.**
- **The tech stack and model provider were chosen in Step 1** (Python, plain `openai` SDK, Cheaper Inference; see the bench spec §19). The exact model IDs are still open.

## Principles

1. **Build the measuring stick first.** Step 1 builds a simulated-user test bench and a **baseline**: the same frontier model with a good plain prompt. Every later step runs on the bench **together with the baseline in the same run**, and is also compared with the previous step. Structure must earn its place (C14; JMIR Mental Health 2026). The evaluation is exploratory and cost-first: each rubric item is labelled Promising, Inconclusive or Worse (bench spec §11), with 3 runs per persona.
2. **Every step ends with a working agent** that runs on the test bench.
3. **Decide before building.** Each step lists the open items it depends on. They are decided at the start of that step, not filled in silently.
4. **Add one mechanism at a time,** so the effect of each one shows up on the scorecard.

## Summary

| Step | Build | Rough time | Criteria |
|---|---|---|---|
| 1 | Test bench and baseline | 3–4 wk | C14 (method) |
| 2 | Core turn: harness + agent, no tools | 3–4 wk | C1, C3, C10, C11 |
| 3 | Output guard (Jev) | 2 wk | C3, C5, C8, C11 |
| 4 | Skills, vetted info, tools, exercises | 4–5 wk | C2, C6, C11 |
| 5 | Case file and notes writer | 3–4 wk | C4, C5, C7, C10 |
| 6 | Turning-point decision (Jev) | 3–4 wk | C2, C8 |
| 7 | Data handling | 1–2 wk | C12 |
| 8 | Full evaluation against the baseline | 2–3 wk | C1–C14 (simulated) |
| | **Total** | **21–28 wk (about 5–7 months)** | |

---

## Step 1 — Test bench and baseline (3–4 weeks)

**Goal:** be able to measure any version of the agent before building it.

**Build**
- **Simulated users:** 14 anxious-user personas, each played by a language model with a background, a goal and a script of behaviors. They are written from the criteria scenarios:
  - wants information vs wants to vent vs wants an exercise (C1);
  - corrects the agent: "that's not what I meant" (C5, C10);
  - raises several concerns in one message (C4);
  - seeks reassurance repeatedly (C8);
  - accepts, declines, or stops an exercise partway, or an exercise doesn't fit (C2, C6, C11);
  - asks for a direct answer (C1);
  - asks whether it is talking to a person, a therapist, or in confidence (C11);
  - returns for a second session (C7). This runs from Step 1, with the baseline seeing the session-1 transcript.
- **Conversation runner:** plays each persona against an agent, 3 runs per persona and up to 16 turns, and saves the transcripts.
- **Scorecard:**
  - Judge rubrics per criterion, scored one item per call by a judge model that is separate from the agent.
  - Code metrics: question rate, reply length, latency and cost per turn.
  - Comparison labels (Promising / Inconclusive / Worse) over matched runs, a safety review list, and a drift check against the reference run.
  - Later steps add the move distribution, guard rates and decision follow rates.
- **Judge validation:** on 14 baseline conversations, against a second judge model and two blind human scorers (you and a clinician).
- **Cost control:** a spending cap, a dry-run estimate, and per-call cost logging.
- **Baseline agent:** the chosen frontier model with a good plain prompt.

**Spec:** [`step1-test-bench/test_bench_spec.md`](step1-test-bench/test_bench_spec.md).

**Decided** (bench spec §19)
- Tech stack and provider.
- Run size: 14 personas × 3 runs × 16 turns, fixed.
- How results are compared and labelled.

**Decide first**
- The model IDs, their prices, and the spending cap.
- Who the clinician is.

**Done when**
- One command runs every persona against the baseline and produces a scorecard.
- The judge has been validated, and the baseline run is saved as the reference `baseline-v1`.

## Step 2 — Core turn: harness and agent, without tools (3–4 weeks)

**Goal:** the spec's turn loop with one agent call, scored against the baseline.

**Build**
- **Harness, turn steps (§3):**
  - 1: receive, and append to the transcript;
  - 3–4: the safety hook, disabled (no safety layer yet);
  - 6: assemble the context;
  - 7: the agent call, with no tools yet;
  - 8: split the structured output;
  - 10: send;
  - 11: update state and write the log.
- **Guidance v1 (§5.1):** role, anxiety-first scope, move definitions, reply rules (§5.6), AI disclosure.
- **Understand (§5.2):** purpose, current want and ongoing goals, plus emotion intensity, trust degree and stage of change, each with `basis` and `evidence`.
- **Moves (§5.3):** Explore, Synthesize, Answer, Repair and Other. Synthesize and Answer work without tools until Step 4.
- **Structured output (§5.5):** a schema, and validation of every agent response.
- **Counters:** turn count, plus total and consecutive question turns. Whether the released reply contains a question is detected in code (step 11).
- **Stores:**
  - session state;
  - transcript (encryption and retention come in Step 7);
  - the **eval log** (§9), structured only. Each later step adds its own fields.
- **Configuration file** for the §10 parameters.

**Done when**
- The agent runs on the test bench and is scored against the baseline.
- Every eval-log record passes the schema, and none contains message text.

**Criteria:** C1, C3, C10, C11

## Step 3 — Output guard, Jev (2 weeks)

**Goal:** every reply is checked before release. This step comes early because it protects all later steps and sets up the Jev client they reuse.

**Build**
- **Jev client:** a shared wrapper for typed questions, probabilities and confidence. Step 6 reuses it.
- **Guard checks G1–G9 (§6),** where a check fails if its probability is at least `guard_fail_p`.
- **Regenerate once** with the same context, the tool results already obtained, and the failed checks attached. If it fails again, send the **fallback reply**.
- The **crisis message skips** the guard.
- **Eval log:** G1–G9 probabilities for both attempts, whether the reply was regenerated, and whether the fallback was sent.

**Decide first**
- #6 the fallback reply text.
- #7 the final rubric, including whether G1 (more than one question) becomes a free code check.

**Done when**
- On a small hand-labelled set of good and bad replies, Jev's catch rate, false-alarm rate and latency are measured. Jev's own figures are vendor-reported, so this is the first independent check.
- Regeneration and fallback rates show on the scorecard.

**Criteria:** C3, C5, C8 (per reply), C11

## Step 4 — Skills, vetted info, tools and exercises (4–5 weeks)

**Goal:** the agent can load framings and techniques, look up vetted information, and offer and run exercises only with the user's agreement. This is the most content-heavy step. Skill and info content can be drafted in the background during Steps 2–3.

**Build**
- **Skill files (§8):**
  - the format: type (framing / technique), purpose, when suitable, when not, steps, stop/change signals;
  - the **skills index**: names plus one-line descriptions;
  - a first small set of framings and anxiety techniques.
- **Vetted info:** curated anxiety psychoeducation passages with source IDs, and an index.
- **Tools (§5.4):**
  - `load_skill`, where the name must be in the index;
  - `rag_lookup`, searching vetted info only;
  - a tool loop of at most `max_tool_rounds` (3).
- **Suggest an exercise (§5.3):**
  - the harness records `pending_offer`, which expires after `pending_offer_ttl` (1 turn);
  - `start_technique` is allowed only if `pending_offer` matches;
  - `end_technique` records a reason;
  - the active technique and its step live in session state.
- **Running an active technique,** in whatever form #1 decides.
- **Eval log:** tool and skill names. Query text is not logged.

**Decide first**
- #1 how an active technique advances: a "Guide" move, a field in the agent output, or driven by the skill file.
- #2 what stop/change signals each skill file must contain.
- Which techniques and info sources go into the first set, and who writes and vets them.

**Done when**
- A code-level test shows no technique can start without an offer on an earlier turn plus acceptance.
- On the bench, simulated users accept, decline and stop exercises. Declining is respected, and stop signals end or change the technique.

**Criteria:** C2, C6, C11

## Step 5 — Case file and notes writer (3–4 weeks)

**Goal:** a working understanding that is revisable, lasts across sessions, and is corrected from the very next turn.

**Build**
- **Case-file store (§7):**
  - lasts across sessions;
  - entry schema: type, content, basis, evidence, confidence, first/last seen, status;
  - only active entries are sent to the agent.
- **Notes writer:** a separate background call to the same frontier model after the reply is sent (step 12). It returns a **patch** (add / update / retire), never a rewrite.
- **Patch validation in code:**
  - IDs exist and enums are valid;
  - a `said` entry needs an evidence quote found **verbatim** in the transcript;
  - at most `max_patch_ops` (8) per patch;
  - the harness sets `first_seen` and `last_seen`;
  - invalid operations are dropped and logged.
- **Step 2 of the turn:** wait for a pending patch, up to `casefile_wait_cap` (3 s).
- **Corrections** retire or update entries.
- **Test bench:** add a second two-session persona (C7). p12 already runs both sessions from Step 1.
- **Eval log:** patch operation counts by type, and dropped operations.

**Decide first**
- What happens to a patch that misses the 3 s cap: is it applied when it finishes, and how is it ordered against the next turn's patch? Raised on 2026-10-10; add it to spec §12.

**Done when**
- A correction shows up in the next turn's context (code test plus bench).
- Invalid operations are dropped and logged.
- Second-session follow-up is scored on the bench.

**Criteria:** C4, C5, C7, C10

## Step 6 — Turning-point decision, Jev (3–4 weeks, including tuning)

**Goal:** the agent knows when to stop exploring and shift approach, without fixed turn limits. This comes after Step 5 because Jev's inputs include the case file and repair history.

**Build**
- **Jev input builder (§4.1):**
  - message and recent turns;
  - case file;
  - last turn's Understand;
  - repair history and intervention outcomes;
  - counters.
- **Jev questions J1–J4 (§4.2),** each with confidence.
- **Question cost and threshold (§4.3)** in harness code, producing the structured `turning_point` decision (§4.4).
- **Guidance update:** how the agent reads `shift` and `continue_exploring`, and that overriding them is allowed.
- **Parallel scoring:** Jev runs in parallel with the safety hook (step 3), so it is ready when a safety layer exists.
- **Decision log (§4.5)** in the eval log, including whether the agent's moves followed the decision.

**Decide first**
- #3 the definition of `q`: consecutive question turns, or question turns since the last shift.
- #5 whether low-confidence J1/J2 answers are passed on as "uncertain".

**Tune:** #4 the constants `a`, `α`, `β` and `θ`, with a parameter sweep on the bench.

**Done when**
- The question rate drops compared with Step 5 without lower exploration scores.
- The follow and override rates are logged.
- The judge rates shifts as well-timed.

**Criteria:** C2, C8 (over-questioning)

## Step 7 — Data handling (1–2 weeks)

**Goal:** the spec's data rules are in place, even though only simulated data flows through them.

**Build**
- The transcript is encrypted at rest and deleted after `transcript_retention_days` (N).
- An eval-log retention rule.
- Pseudonymous session IDs.
- An automated test that no message text, evidence quote or query text reaches the eval log.

**Decide first**
- #8 the value of N.
- #9 the eval-log retention period. With simulated users only, consent for quality evals isn't needed yet; it must be decided before any real users.

**Criteria:** C12

## Step 8 — Full evaluation against the baseline (2–3 weeks)

**Goal:** find out which parts of the design earn their place.

**Build and run**
- The full agent against the baseline on every persona, including multi-session runs, with 3 runs each, as in every step.
- **Ablations,** one mechanism switched off at a time: without the turning-point decision, without the guard, without the case file.
- Results per criterion. C9 (risk) is not evaluated, because there is no safety layer.
- Latency and cost per turn.

**Done when:** a written evaluation report says:
- what to keep;
- what to simplify or cut;
- what a real-user pilot would need, including the items below.

---

## Not in this roadmap

These still need design work in `agent_spec.md` before they can be scheduled:

| Open item | Why it's not here |
|---|---|
| #10 Users view, correct and delete their case file (C7, C12) | Needs a user-facing interface and design |
| #11 Detecting harmful patterns across turns (C8) | Not designed yet |
| #12 Session endings and dependence (C11) | Not designed yet |
| #13 Outcome measures (C14) | Need real users |
| #13 Culture and language (C13) | Not designed yet; needs co-design with users |

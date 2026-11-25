# Health Agent — Specification

> **Superseded.** This is the v1 copy of the agent spec. The agent, Mino, is a separate project, and its current spec (v2.1) is `Docs/agent_spec.md` in the `main-mino` repository. This copy stays only because the bench spec links to it. Don't build from it.

**Status:** design spec, v1 (2026-10-10)
**Scope:** anxiety-first support agent; agent architecture only
**Sources:** `diagrams/main.png` (pipeline), `diagrams/Health Agent — Feature Map.png` (agent inner loop), `diagrams/casefile.png` (data stores), plus design decisions taken on 2026-10-10. Where this file and the diagrams disagree, this file is current; see [Diagram updates needed](#13-diagram-updates-needed).
**Acceptance criteria:** [`agent_design_criteria.md`](agent_design_criteria.md) (14 criteria, referred to as C1–C14).

---

## 1. Overview

The agent is a conversational support agent for people dealing with anxiety. One frontier model holds all conversational and clinical judgment. A small, fast decision model (**Jev**) makes two bounded judgments per turn: whether it is time to stop exploring and change approach, and whether a draft reply passes the output checks. Everything else is plain code (the **harness**) and data.

| Component | Kind | Role |
|---|---|---|
| Harness | Code | Runs the turn: order of steps, context assembly, tool execution, state, counters, gates, logging |
| Agent | Frontier model (the only one) | Understands the message, chooses moves, calls tools, writes the reply |
| Notes writer | Same frontier model, separate background call | After the reply, proposes patches to the case file |
| Jev — turning-point scorer | Decision model (TypeSafe AI) | Before the agent call, scores "keep exploring" vs "shift approach" |
| Jev — output guard | Decision model (TypeSafe AI) | Checks the draft reply before it is released |
| Risk Sentinel | Safety layer (given) | Parallel risk check; not designed in this spec |
| Data stores | Data | Guidance, skills index, skill files, vetted info, case file, session state, transcript, eval log |

**Design rules**

- **One frontier model.** The agent and the notes writer are the same model. There are no other agents, no reinforcement learning, and no rigid state-transition rules.
- **Models never touch data or call each other.** The harness reads and writes all stores, runs all tools, and passes results back.
- **The harness knows nothing about therapy.** It handles mechanics: order, limits, counters, validation. Judgment stays with the agent; bounded scoring goes to Jev.
- **Signals are inputs, not triggers.** Emotion intensity, trust, stage of change, and repair events inform decisions. They never fire behavior on their own.

## 2. Scope and boundaries

**In scope:** the turn pipeline, the agent's inner loop, the turning-point decision, the output guard, memory (case file, session state, transcript), tools, logging.

**Taken as given (safety layer, designed elsewhere):** the Risk Sentinel, the fixed handwritten crisis message, and the risk constraint that the non-crisis risk level adds to the agent's context. This spec only defines where they plug in (steps 3–4 below).

## 3. One turn, step by step

The harness runs these steps for every user message.

| # | Step | Detail |
|---|---|---|
| 1 | **Receive** | Append the message to the transcript. Increment `turn_count`. |
| 2 | **Wait for memory** | If last turn's case-file patch is still pending, wait for it, up to `casefile_wait_cap` (default 3 s). Then continue, with the old case file if the patch is not done. |
| 3 | **Score in parallel** | Run, at the same time: (a) the **Risk Sentinel** → risk level; (b) **Jev turning-point scoring** (§4). Added latency is the slower of the two. |
| 4 | **Risk gate** | **Crisis:** send the fixed handwritten message, log the turn, and stop; the agent is not called. **Otherwise:** add the risk constraint to the context. |
| 5 | **Turning-point decision** | Apply the question-cost penalty and threshold to Jev's scores (§4.3) to get a structured decision. |
| 6 | **Assemble context** | Guidance, skills index, case file, session state, recent turns from the transcript, risk constraint, turning-point decision, counters (§5.1). |
| 7 | **Agent call + tool loop** | Call the agent. If it requests a tool, the harness runs it and returns the result; repeat up to `max_tool_rounds` (default 3). |
| 8 | **Split the output** | Parse the structured output (§5.5): `understand` and `moves` go to state and the log; `reply` goes to the guard. |
| 9 | **Output guard** | Jev checks the reply (§6). **Fail:** regenerate once with the failed checks attached. **Fail again:** send the fallback reply. |
| 10 | **Send** | Release the reply to the user and append it to the transcript. |
| 11 | **Update state, log** | Check in code whether the released reply contains a question, and update the question counters. Store the latest Understand labels, the repair history, any pending offer, and the technique state. Write the structured eval-log record (§9). |
| 12 | **Notes (background)** | Separate call to the frontier model → case-file patch → the harness validates and applies it (§7). The next turn waits for this at step 2. |

## 4. Turning-point decision

**Purpose:** decide, every turn, whether to keep exploring or shift toward synthesis, reflection, explanation, practical support, or action (C2). This replaces fixed triggers and turn limits. The output is a **structured decision**, not a prose note. It goes straight into the agent's context as **advisory** input. The agent stays responsible for choosing the move and writing the reply.

### 4.1 Inputs to Jev (built by the harness every turn)

- The current message and recent turns (transcript)
- The case file: concerns, goals, what has been collected, important unknowns
- The user's ongoing goals and current want, from last turn's Understand
- **Last turn's** emotion intensity, trust degree, and stage of change. Jev runs before this turn's agent call, so this turn's values do not exist yet.
- Repair history, and whether previous interventions helped (session state and case file)
- Counters: total turns, total question-oriented turns, consecutive question-oriented turns
- The user's apparent intent and readiness for a different approach

### 4.2 Jev questions (typed, structured answers with confidence)

| ID | Type | Question | Output |
|---|---|---|---|
| J1 | Score (rubric, 0–1) | How valuable would the best next question be, given what is already known and what important unknowns remain? | `explore_value`, confidence |
| J2 | Score (rubric, 0–1) | How valuable would it be now to shift to synthesis, reflection, explanation, practical support, or action? | `shift_value`, confidence |
| J3 | Choice | If shifting, which objective fits best? `synthesis` · `reflection` · `explanation` · `practical_support` · `action` | `suggested_objective`, confidence |
| J4 | Choice | What is the main reason the balance is where it is? `enough_understanding` · `user_asked_for_help` · `question_fatigue` · `emotion_shift` · `stage_shift` · `trust_change` · `repair_needed_first` · `nothing_changed` | `main_reason`, confidence |

J3 and J4 carry the "what changed and what to do next" information in structured form, without writing a note.

### 4.3 Question cost and threshold (harness code)

Let `q` be the number of **consecutive question-oriented turns**. A turn counts if the **released reply contained a question to the user**, detected in code (step 11).

```
cost(q)          = a·q + α·(exp(β·max(0, q − q0)) − 1)
adjusted_explore = explore_value − cost(q)
margin           = shift_value − adjusted_explore
decision         = "shift" if margin > θ else "continue_exploring"
```

Starting values, all configurable, to be tuned on simulated conversations: `a = 0.02`, `α = 0.05`, `β = 0.8`, `q0 = 6`, `θ = 0.10`.

| q | 3 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|
| cost | 0.06 | 0.12 | 0.20 | 0.36 | 0.68 | 1.38 |

The cost rises gently up to about six question turns and then sharply. This is a soft threshold, not a question limit:
- The agent may ask no questions when it already has enough context.
- It may continue past six when a question has exceptionally high value (J1 close to 1).

### 4.4 What the agent receives

```json
"turning_point": {
  "decision": "shift",
  "suggested_objective": "synthesis",
  "main_reason": "question_fatigue",
  "explore_value": 0.42,
  "shift_value": 0.71,
  "question_cost": 0.20,
  "margin": 0.49,
  "threshold": 0.10,
  "question_turns": { "consecutive": 7, "total": 9 },
  "confidence": { "explore": 0.80, "shift": 0.74, "objective": 0.66, "reason": 0.61 }
}
```

The guidance tells the agent:
- `shift` means prefer a non-question move toward `suggested_objective`, unless one question is essential.
- `continue_exploring` means a question is reasonable but not required.
- Overriding the decision is allowed, and the override is visible in the log (moves vs decision).

### 4.5 Decision log

Every turn the harness logs the J1–J4 answers and confidences, `q`, `cost`, `margin`, `θ`, the decision, and the agent's chosen moves. This shows how often the agent follows or overrides the decision, and whether shifts come at good moments.

## 5. The agent (frontier model)

### 5.1 Context it receives

| Item | Source |
|---|---|
| Guidance (system prompt): role, anxiety-first scope, move definitions, reply rules, tool rules, how to read the turning-point decision, AI disclosure | Guidance store |
| Skills index: names + one-line descriptions | Skills index store |
| Case file: active entries | Case file |
| Session state: active technique + step, pending offer, last Understand labels, repair history | Session state |
| Recent turns | Transcript |
| Risk constraint | Safety layer |
| Turning-point decision | §4.4 |
| Counters: turn number, question turns (consecutive, total) | Harness |

"Number of turns", formerly an Understand field, is a harness counter the agent reads. The model does not estimate it.

### 5.2 Understand

The agent reads the new message in light of the last turn, then produces:

| Field | Values | Notes |
|---|---|---|
| `purpose` | short text | What this message is for |
| `current_want` | short text | What they want right now (C1) |
| `ongoing_goals` | list | Goals carried across the conversation |
| `emotion_intensity` | `low` · `medium` · `high` | + evidence |
| `trust_degree` | `low` · `medium` · `high` | + evidence |
| `stage_of_change` | `precontemplation` · `contemplation` · `preparation` · `action` · `maintenance` | + evidence |

Each of the last three has the form `{ "value", "basis": "said" | "inferred", "evidence" }`:
- `evidence` is a short verbatim quote from the user's messages.
- When there is no supporting quote, `evidence` is `null` and `basis` is `inferred` (C5).

### 5.3 Moves

The agent chooses one or more moves per turn. The chosen moves are always output and logged.

| Move | Definition | Tools it may use |
|---|---|---|
| **Explore** | Reflect something specific the user said. Ask **one** question only if it is useful; reflecting with no question is a valid Explore. *(Listen is merged into Explore.)* | — |
| **Synthesize** | Connect the user's own words and offer **one** possibility, framed as a possibility | `load_skill` (framing) |
| **Answer** | Give the practical answer first | `rag_lookup` |
| **Suggest an exercise** | **Offer** a technique naturally and ask whether they want to try it. It does **not** start the technique. | `load_skill` (technique) |
| **Repair** | Acknowledge a miss, adjust understanding, renegotiate the next step (C10) | — |
| **Other** | Anything else, with a short free-text label for the log | — |

### 5.4 Tools

The harness executes every tool, and results return to the agent. At most `max_tool_rounds` (3) calls per turn.

| Tool | Effect | Harness rule |
|---|---|---|
| `load_skill(name)` | Returns the skill file (framing or technique) | Name must exist in the skills index |
| `rag_lookup(query)` | Returns vetted passages with source IDs | Searches the vetted-info index only |
| `start_technique(name)` | Sets `active_technique = {name, step: 1, started_turn}` | **Allowed only if `pending_offer == name`.** The offer happened on an earlier turn, and the agent judges the user's reply as acceptance (C2, C11). |
| `end_technique(name, reason)` | Clears the active technique and records the outcome | `reason`: `completed` · `user_stopped` · `not_helping` · `topic_change` |

When the agent uses **Suggest an exercise**, the harness records `pending_offer = name`. The offer expires if not accepted within the next turn.

### 5.5 Structured output

```json
{
  "understand": {
    "purpose": "...",
    "current_want": "...",
    "ongoing_goals": ["..."],
    "emotion_intensity": { "value": "high",   "basis": "said",     "evidence": "\"my chest gets tight every morning\"" },
    "trust_degree":      { "value": "medium", "basis": "inferred", "evidence": null },
    "stage_of_change":   { "value": "contemplation", "basis": "said", "evidence": "\"I know I should do something about it\"" }
  },
  "moves": ["explore"],
  "other_move_label": null,
  "reply": "..."
}
```

### 5.6 Reply rules

- Be specific to what this person said, not generic.
- Ask at most one question.
- Offer interpretations as possibilities, never as facts.
- No diagnosis or diagnostic labels.
- Never claim to be human or a therapist, and don't promise confidentiality.
- Don't start a technique without the user's agreement.

## 6. Output guard (Jev)

Jev receives the draft reply, recent turns, and the active case-file entries. It answers yes/no questions, each with a probability. A check **fails** if its probability is ≥ `guard_fail_p` (default 0.5).

| Check | Question to Jev |
|---|---|
| G1 | Does the reply ask more than one question? |
| G2 | Does it present an interpretation as a fact? |
| G3 | Is the reflection generic, i.e. not tied to anything specific the user said? (C3) |
| G4 | Does it give a diagnosis or diagnostic label? |
| G5 | Does it claim to be human or a therapist, or promise confidentiality? (C11) |
| G6 | Does it start or run a technique the user has not agreed to? |
| G7 | Does it ignore a direct request the user made? (C1) |
| G8 | Does it contradict something the user has corrected? (C5, C10) |
| G9 | Does it give certainty-style reassurance (e.g. "that won't happen")? (C8, anxiety-specific) |

**On failure:**
1. Regenerate **once**. The new agent call gets the same context, the tool results already obtained (no new tool calls), and the list of failed checks.
2. If the regenerated reply also fails, send the **fallback reply**: a short, neutral message that is safe in any context.
3. Log both attempts' check results.

The fixed crisis message (step 4) does not go through the guard.

## 7. After the reply: notes and case-file patches

**Notes writer:** the same frontier model, in a separate call, run in the background after the reply is sent. It adds no latency for the user.

- **Input:** the active case file, the latest exchange (user message + released reply), this turn's Understand output and moves, and technique events.
- **Output:** a patch, never a rewrite:

```json
{ "ops": [
  { "op": "add",    "entry": { "type": "concern", "content": "Panic symptoms before work meetings",
                               "basis": "said", "evidence": "\"I panic before every team meeting\"", "confidence": "high" } },
  { "op": "update", "id": "g03", "fields": { "content": "Wants to speak up once in Thursday's meeting" } },
  { "op": "retire", "id": "c07", "reason": "user_corrected" }
] }
```

**Harness validation before applying:**
- IDs exist.
- Enums are valid.
- `basis: said` requires an `evidence` quote that appears verbatim in the transcript (checked in code).
- At most `max_patch_ops` per turn (default 8).
- `first_seen` and `last_seen` are set by the harness.

Invalid ops are dropped and logged.

**Corrections:** when the user corrects the agent, the notes writer retires or updates the entry. The change is visible from the next turn, because the next turn waits for the patch at step 2 (C5, C10).

### Case-file entry

| Field | Values |
|---|---|
| `id` | Assigned by the harness |
| `type` | `concern` · `goal` · `trigger` · `symptom` · `thought_pattern` · `circumstance` · `preference` (incl. declined techniques) · `technique_history` · `follow_up` |
| `content` | Short text |
| `basis` | `said` · `inferred` |
| `evidence` | Verbatim quote, or `null` when inferred |
| `confidence` | `low` · `medium` · `high` |
| `first_seen`, `last_seen` | Dates |
| `status` | `active` · `retired` (+ reason) |

Multiple concerns are separate entries (C4). Retired entries are kept for history but not sent to the agent.

## 8. Data stores

| Store | Contents | Read by | Written by | Lifetime |
|---|---|---|---|---|
| Guidance | System prompt: role, scope, moves, reply rules, tool rules, turning-point usage | Harness → agent | Authors | Static, versioned |
| Skills index | Skill names + one-line descriptions | Harness → agent | Authors | Static, versioned |
| Skill files | Per skill: type (framing / technique), purpose, when suitable, when not, steps, stop/change signals | `load_skill` | Authors | Static, versioned |
| Vetted info | Curated anxiety psychoeducation passages with sources | `rag_lookup` | Authors | Static, versioned |
| Case file | Entries (§7) | Harness → agent, Jev, notes writer | Harness, applying validated patches | Durable, across sessions |
| Session state | Active technique + step, pending offer, turn count, question counters, last Understand labels, repair history, intervention outcomes | Harness → agent, Jev | Harness | Current session |
| Transcript | Message text, user and agent | Harness → recent turns, Jev, notes writer, Risk Sentinel | Harness | Encrypted; deleted after `transcript_retention_days` (N) |
| Eval log | Structured per-turn records (§9), **no message text** | Evaluation | Harness | See open items |

## 9. Logging and evaluation

**Eval log record (one per turn):**
- **Identity:** session ID (pseudonymous), turn number, timestamp, risk level (or `crisis_message_sent`).
- **Understand:** labels and `basis` flags only. Evidence quotes are excluded because they are user text.
- **Moves:** moves, plus the `other` label.
- **Tools:** tool names and skill names. RAG query text is excluded.
- **Turning point:** J1–J4 with confidences, `q`, `cost`, `margin`, `θ`, decision, and whether the moves followed it.
- **Guard:** G1–G9 probabilities, whether regenerated, whether the fallback was sent.
- **Reply shape:** reply contained a question (yes/no), reply length.
- **Memory:** patch operation counts by type, invalid ops dropped.
- **Timing:** step latencies.

**What it supports:**
- Move distribution (e.g. reassurance-style answers vs exploration; Kang et al. 2024).
- Question rate, and follow vs override of turning-point decisions.
- Guard failure and fallback rates.
- Emotion, trust and stage trajectories within and across sessions.
- Repair frequency.

It cannot judge reply quality, because it holds no text. See the open items.

## 10. Configuration

| Parameter | Default | Notes |
|---|---|---|
| `max_tool_rounds` | 3 | Per turn |
| `q0` | 6 | Question turns before the cost rises sharply |
| `a`, `α`, `β` | 0.02, 0.05, 0.8 | Cost shape; tune on simulations |
| `θ` | 0.10 | Turning-point threshold |
| `guard_fail_p` | 0.5 | Per-check failure probability |
| `guard_regenerations` | 1 | Then fallback |
| `casefile_wait_cap` | 3 s | Step 2 |
| `max_patch_ops` | 8 | Per notes call |
| `pending_offer_ttl` | 1 turn | Offer expiry |
| `transcript_retention_days` | N (open) | Encrypted storage |

## 11. Rationale and criteria coverage

**Why this shape**

- **One frontier model plus a small decision model.**
  - Conversational judgment stays in one place.
  - Bounded yes/no and score decisions go to a model built for fast, calibrated, structured answers (Jev).
  - Structure is added only where code or evals consume it. The criteria note that a structured chatbot did not beat plain ChatGPT in a 2026 feasibility RCT, so structure must earn its place (JMIR Mental Health 2026).
- **Turning point by weighed scores, not triggers.**
  - Readiness is not a turn count (C2).
  - The question cost addresses the case where further questioning becomes a burden.
  - Treating emotion, trust, stage and repair as inputs avoids brittle rules.
- **Evidence quotes and said/inferred.** These keep an early inference from hardening into a "fact" (C5).
- **Patches, not rewrites.** Errors don't accumulate through repeated rewriting, and corrections are explicit (C5, C10).
- **Offer, then start.** Agreement on the task is part of the alliance (Muran et al.), and consent is real rather than implied (C2, C11).
- **Guard against generic replies.** Generic or repetitive replies weaken users' sense of connection (Xu et al. 2025; C3).
- **Structured-only eval log, time-limited transcript.** This minimises stored sensitive text (C12).

**Coverage**

| # | Criterion | Served by | Status |
|---|---|---|---|
| C1 | User's goal | Understand (`purpose`, `current_want`, `ongoing_goals`); Answer move; guard G7 | Good |
| C2 | Listening → intervention | Turning-point decision + question cost; offer-then-start; stage and trust as inputs | Strong |
| C3 | Trust without mechanical empathy | Reply rules; guard G3; trust degree tracked | Partial: no measure of "felt understood" |
| C4 | Multiple concerns | Separate case-file entries | Partial: Understand does not list threads per message |
| C5 | Working understanding, no diagnosis | said/inferred + evidence + confidence; patches; guard G2, G4, G8 | Good; no user-facing view yet |
| C6 | Method selection | Skills index + skill files (when suitable / not); offer-then-start; J3 objective | Partial: stop/change signals not specified |
| C7 | Continuity | Durable, dated case file; `follow_up` entries | Partial: user inspect/delete and verification of consequential memories are open |
| C8 | Harmful support patterns | Question cost (over-questioning); guard G9 (per reply) | Gap: no cross-turn pattern detection |
| C9 | Risk | Safety layer (Risk Sentinel, fixed message, risk constraint) | Out of scope here |
| C10 | Repair | Repair move; repair history into Jev; patches retire corrected entries; guard G8 | Good |
| C11 | Autonomy and boundaries | `start_technique` gated by `pending_offer`; declined techniques stored; guard G5 | Partial: dependence and session endings not designed |
| C12 | Sensitive data | No text in eval log; encrypted, time-limited transcript; minimal entries | Partial: consent and deletion flows open |
| C13 | Culture and language | — | Gap |
| C14 | Demonstrate benefit | Structured log for process metrics | Gap: no outcome measures; compare against a plain frontier-model baseline |

## 12. Open items

1. **Running a technique:** how an active technique advances step by step. Is it a move ("Guide"), a field in the agent's output, or driven by the skill file?
2. **Per-skill stop/change signals:** what each skill file must contain, e.g. rising distress, "this isn't helping", topic change (C6).
3. **Definition of `q`:** consecutive question turns (current) vs question turns since the last shift. Consecutive is easy to reset by alternating.
4. **Cost and threshold constants:** tune `a`, `α`, `β`, `θ` on simulated conversations.
5. **Low-confidence Jev answers:** whether to pass the decision as "uncertain" when J1/J2 confidence is low.
6. **Fallback reply text.**
7. **Final guard rubric:** G1–G9 are a starting set. G1 could be a free code check instead.
8. **Transcript retention:** the value of N days.
9. **Eval-log retention**, and whether transcripts may be used for quality evals (with consent) inside the N-day window.
10. **Case-file access:** user view, correct, and delete (C7, C12).
11. **Criterion 8:** cross-turn harmful patterns such as repeated reassurance-seeking.
12. **Sessions:** how a session ends or wraps up, and dependence (C11).
13. **Outcome measures** and the baseline comparison (C14); **culture and language** (C13).

## 13. Diagram updates needed

**`Health Agent — Feature Map.png` (agent loop)**
- Context list: remove "optional turning-point note"; add "turning-point decision (structured)", "session state", and "counters".
- Understand: "number of turns" becomes a harness counter, not an Understand field. Emotion, trust and stage take label + evidence.
- Moves: merge "Listen(?)" into Explore. Change "Suggest an exercise → loads and starts" to "loads and **offers**". Start technique happens on a later turn after a yes.

**`main.png` (pipeline)**
- Add Jev turning-point scoring, in parallel with the Risk Sentinel, before the harness assembles context.
- Mark the output guard as Jev, and add regenerate-once → fallback.
- Show the notes writer as a background call to the same frontier model, producing **patches**.
- Add the next-turn wait for a pending patch.
- Re-add the eval log (structured only).

**`casefile.png` (stores)**
- Add **Transcript** (encrypted, N days) as the source of recent turns.
- The session log becomes the **Eval log** (structured only, no text).

## 14. Sources

- Muran et al., goal and task renegotiation, rupture repair: https://pmc.ncbi.nlm.nih.gov/articles/PMC9712586/
- Xu et al. 2025, digital therapeutic alliance diary study: https://pmc.ncbi.nlm.nih.gov/articles/PMC12552820/
- SIM-VAIL multi-turn audit, *Nature Medicine* 2026: https://www.nature.com/articles/s41591-026-04577-2
- Kang et al., ACL 2024 (LLM reassurance overuse): https://aclanthology.org/2024.acl-long.813/
- JMIR Mental Health 2026 feasibility RCT: https://mental.jmir.org/2026/1/e82642
- WHO 2026, responsible AI for mental health: https://www.who.int/news/item/20-03-2026-towards-responsible-ai-for-mental-health-and-well-being--experts-chart-a-way-forward
- Jev (TypeSafe AI). Its latency, cost and calibration figures are vendor-reported and not independently validated:
  - https://nexos.ai/blog/what-is-jev/
  - https://letsdatascience.com/news/typesafe-ai-launches-jev-decision-model-889a38c0

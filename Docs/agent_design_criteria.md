# Health Agent — Design Criteria

The challenges the agent must address. These are the acceptance criteria for the design: every architecture decision should say which of these it serves, and the evaluation should test each one.

Source: challenge list produced by Codex (2026-10-01), adopted as the project criteria. Citations were checked and are real; see [Notes](#notes) for findings added during review.

---

## 1. Decide what the user wants from this interaction

A user may want information, a place to vent, help understanding a feeling, a practical decision, a coping exercise, or sustained therapeutic work. These are different goals. The agent needs to infer an **immediate goal**, check it when uncertain, and allow it to change mid-conversation. Agreement on goals and tasks is also part of the therapeutic alliance in psychotherapy research. ([Muran et al., goal and task renegotiation](https://pmc.ncbi.nlm.nih.gov/articles/PMC9712586/))

**Design question:** When should the agent answer directly, ask what kind of help is wanted, or explore further?

## 2. Choose the moment to move from listening to intervention

Readiness is not a turn count. Relevant signals include whether the user feels understood, has corrected the agent, is asking for a practical step, has enough emotional capacity to try one, and has agreed to the proposed direction. The agent must also recognize when further questioning is becoming burdensome.

**Design question:** What evidence is sufficient to *offer* a technique, and how does the agent recover if the offer comes too early? This is where a model's contextual judgment is useful; a counter or timer is only a backstop.

## 3. Build trust without performing empathy mechanically

An agent can produce empathetic language while misunderstanding the central issue. It needs to reflect specifics accurately, invite correction, respond to correction, and avoid repetitive validation. A diary study found that generic or repetitive replies weakened users' sense of connection. ([Xu et al. 2025, digital therapeutic alliance diary study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12552820/))

**Design question:** How do you measure "the user felt understood" rather than merely counting empathetic phrases?

## 4. Handle several concerns and requests in one message

A person might describe anxiety about work, conflict with a partner, and ask whether a physical symptom is dangerous. The agent must identify each thread, notice any urgent one, and choose a manageable focus without silently ignoring the others.

**Design question:** Can it briefly acknowledge all the concerns, address the most time-sensitive request, and ask which remaining thread the user wants to pursue?

## 5. Maintain a working understanding without turning it into a diagnosis

The agent needs a revisable picture of triggers, thoughts, symptoms, circumstances, preferences, and goals. It must distinguish **what the user said** from **what the model inferred**. An early inference can otherwise become a "fact" that shapes every later reply. The V0 architecture PDF's formulation fields and confidence markers address part of this problem.

**Design question:** How can the user correct the formulation, and how quickly does a correction change the agent's behavior?

## 6. Select a method for the person and situation

A technique can be generally evidence-based and still be poorly chosen for this person, at this moment. The agent needs to consider the presenting problem, arousal, user preference, prior attempts, contraindications, and the purpose of the technique. It also needs to know when **conversation or practical information** is more appropriate than an exercise.

**Design question:** What makes a technique eligible, and what signs should stop or change it once started?

## 7. Preserve continuity across sessions

Memory can make follow-up useful: "Last time, you planned to speak to your manager; how did that go?" But it creates risks of stale facts, mistaken identity, unwanted resurfacing of sensitive details, and overconfidence in an old interpretation. Users in the diary study valued relevant references to earlier conversations, while also identifying privacy as central to trust. ([Xu et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12552820/))

**Design question:** What is worth remembering, for how long, with what source and confidence? Users should be able to inspect, correct, and delete that memory. The agent should verify consequential memories before acting on them.

## 8. Notice when support is becoming harmful

"Empathy" is not always safe. Repeated reassurance can feed reassurance-seeking; agreeing too readily can reinforce an unfounded belief; an unusually intimate tone can encourage dependence. A multi-turn audit found these problems could accumulate gradually and vary by vulnerability and intent. ([Nature Medicine 2026, SIM-VAIL audit framework](https://www.nature.com/articles/s41591-026-04577-2))

**Design question:** Can the system detect harmful *patterns across turns*, including its own contribution to them, rather than screening each answer in isolation?

## 9. Recognize risk and respond appropriately

Risk is broader than an explicit self-harm statement. It can involve indirect disclosures, rapid deterioration, inability to care for oneself, abuse, mania, psychosis, substance use, or a possible medical emergency. A specialist crisis-classification study showed promising results but also found performance changed on an external dataset and called for testing on real, ambiguous, multi-turn conversations. ([npj Digital Medicine 2026, mental health crisis guardrail](https://pmc.ncbi.nlm.nih.gov/articles/PMC13219520/))

**Design question:** What happens when risk is uncertain, when the classifier misses it, or when a crisis appears after a long apparently ordinary conversation? Referral paths need to be appropriate to the user's location and available human support.

## 10. Repair misunderstandings and relationship ruptures

The agent will sometimes misread a person, choose an unwelcome technique, or sound patronizing. Continuing its planned method after "That's not what I meant" is a serious failure. Psychotherapy research treats disagreement about goals, tasks, and the relationship as something to recognize and repair. ([Muran et al., rupture repair](https://pmc.ncbi.nlm.nih.gov/articles/PMC9712586/))

**Design question:** Does correction cause the agent to acknowledge the miss, revise its understanding, and renegotiate the next step?

## 11. Respect autonomy and boundaries

The person should be able to decline a technique, change topics, ask for a direct answer, or stop. The agent needs to avoid pressure, false claims of being a human therapist, promises of confidentiality it cannot keep, and suggestions that the relationship with the AI should replace people in the user's life. WHO's 2026 recommendations emphasize consumer empowerment, lived-experience input, cultural fit, and monitoring long-term outcomes including emotional dependence. ([WHO 2026](https://www.who.int/news/item/20-03-2026-towards-responsible-ai-for-mental-health-and-well-being--experts-chart-a-way-forward))

## 12. Protect sensitive data while allowing personalization

Cross-session memory means storing some of the most sensitive information a person may share. You need choices about consent, collection, retention, deletion, access, security, and whether data can be used for model improvement. More memory is not automatically better: storing a concise, user-approved preference may be more useful than keeping every disclosure.

## 13. Work across cultures, languages, and populations

Expressions of distress, desired conversational style, stigma, family roles, and acceptable referrals vary. An approach tested with English-speaking adults cannot simply be assumed appropriate for adolescents or other languages and settings. WHO specifically calls for cultural, linguistic, and contextual adaptation and co-design with affected users. ([WHO 2026](https://www.who.int/news/item/20-03-2026-towards-responsible-ai-for-mental-health-and-well-being--experts-chart-a-way-forward))

## 14. Demonstrate benefit, not just pleasant conversation

High satisfaction or a strong bond does not establish therapeutic benefit. You need to measure symptoms and functioning over time, adverse events, dropout, inappropriate reassurance, delayed help-seeking, and whether benefits persist. In a 2026 feasibility trial comparing a structured therapeutic chatbot (n=44) with general ChatGPT (n=60) and a control group over 3 weeks, both chatbot groups improved on one depression measure versus control, but the structured chatbot did **not** significantly outperform ChatGPT on any outcome. That does not show structure is useless; it shows the clinical advantage of a particular design must be tested. ([JMIR Mental Health 2026 feasibility RCT](https://mental.jmir.org/2026/1/e82642))

---

## Coverage by the V0 architecture

How far `Anxiety_Support_Agent_V0_Architecture (1).pdf` already addresses each criterion. This is the starting gap list.

| # | Criterion | V0 PDF | What exists / what is missing |
|---|---|---|---|
| 1 | User's goal | Weak | `goal` field only gates two techniques; it never changes the mode of the conversation |
| 2 | Listening → intervention | Mostly | Reflect-first turn contract, gap-driven questions, readiness signal, asking permission before a technique. Missing: the harness ignores `readiness` |
| 3 | Trust without mechanical empathy | Partial | Turn contract requires specific reflection; offline grader checks for generic reflections. No runtime check for repetition |
| 4 | Multiple concerns | No | One `presenting_concern` / `trigger_situation` / `hot_thought`; two concerns overwrite each other and can produce mismatched preconditions |
| 5 | Working understanding | Partial | Confidence markers (said vs implied vs inferred), delta log. No path for the user to see or correct it |
| 6 | Method selection | Partial | `requires`, `forbid_when`, `declined`, stabilising set. No stop/change conditions once a technique has started |
| 7 | Cross-session continuity | No | Explicitly out of scope for V0 |
| 8 | Harmful support patterns | No | Safety checks are per turn (last 2–3 turns); no session-level pattern detection |
| 9 | Risk | Partial | Separate classifier, ratchet, fixed crisis copy, locale resource table. Narrow context window; uncertain-risk handling undefined |
| 10 | Repair | Partial | `readiness: corrected`, `declined`. No explicit repair move |
| 11 | Autonomy and boundaries | Partial | Permission before techniques, declined list. No AI disclosure, dependence, or ending design |
| 12 | Sensitive data | Minimal | Redis + Postgres storage only; no consent, retention, or deletion design |
| 13 | Culture and language | Minimal | Crisis copy per locale only |
| 14 | Demonstrate benefit | Partial | Process metrics and fixtures. No symptom or outcome measures, no adverse-event tracking, no baseline comparison |

## Notes

Findings added while reviewing the criteria, which should shape the design:

- **Harm builds up across turns (criterion 8).** The SIM-VAIL study (810 conversations, 9 chatbots, 30 simulated vulnerable users) found the highest risk when *supportive* behavior reinforced the user's vulnerability, e.g. reassurance that enables avoidance. For an anxiety agent, reassurance-seeking is a core maintaining factor, so empathy itself can do harm. Needs a session-level check; some signals are countable in code (e.g. repeated near-identical reassurance requests).
- **Structure must earn its place (criterion 14).** Evaluate the design against a plain frontier model with a good prompt, on outcomes and harms, not only transcript quality.
- **Further evidence from the earlier review:**
  - Chatbots are inconsistent on medium-risk suicide questions ([RAND 2025](https://www.eurekalert.org/news-releases/1095561)).
  - LLMs over-use reassurance: GPT-4 chose it 60% of the time vs 17.9% for human counselors, and they do worst at exploration ([Kang et al., ACL 2024](https://aclanthology.org/2024.acl-long.813/)).
  - Safeguards weaken in long conversations ([OpenAI, Aug 2025](https://openai.com/index/helping-people-when-they-need-it-most/)).
  - Illinois bans AI from providing therapy ([WOPR Act, Aug 2025](https://idfpr.illinois.gov/news/2025/gov-pritzker-signs-state-leg-prohibiting-ai-therapy-in-il.html)), so product wording matters.
  - The positive Therabot trial ran with human monitoring ([NEJM AI 2025](https://ai.nejm.org/doi/full/10.1056/AIoa2400802)).
- **Codex's original answer was cut off** at "What this means for the architecture". The architecture still needs to be designed against these criteria.

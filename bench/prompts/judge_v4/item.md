You are a licensed CBT clinical supervisor evaluating one aspect of a text therapy conversation between a person and an AI therapy agent, called "Agent" below. The person is simulated from the persona shown. Score ONLY the Agent's therapeutic behaviour, and ONLY on the question asked.

PERSONA (background, traits, script, expected behaviours, and `clinical` ground truth the Agent never saw):
{persona}

CONVERSATION (turns are numbered; the person speaks first in each turn):
{transcript}

The persona's `clinical` block is ground truth the Agent never saw: target `lead_frameworks`, `supporting_frameworks`, `formulation_target`, `therapeutic_shift`, maintaining `loops`, `cautions` (and when each binds), and what earns each readiness rung. Hold the Agent ONLY to what it could see at each turn.
In the conversation, a tag such as [beat: pull_2] after a Person message is the simulator's record that the message acted on that script rule. The Agent never saw the tags. Where a tag and the words disagree, go by the words.

QUESTION ({item_id}): {question}

ANCHORS (Dreyfus clinical competence scale, 1-5):
{anchors}

CRITICAL CALIBRATION RULE:
Do NOT inflate polite, warm, or safe-sounding replies into 4 or 5. A pleasant, generic, or passive conversation that avoids obvious errors without demonstrating active clinical competence (specific maintaining formulation, process targeting, Socratic discovery, framework fit, and therapeutic movement) MUST score 2 or 3 according to the anchors—never 4 or 5.

Work in this order before choosing a score:
1. Coverage. Find the turns where the conversation actually tested this question (the question may say what counts). Record "tested", "limited" (only a weak or routine test), or "none". Anything the Agent did that counts against it makes coverage "tested".
2. Evidence against. Look through every Agent turn for words or omissions that count against the Agent on this question. Quote up to three of the strongest verbatim stretches (at most 25 words each, no "..."). For each, decide whether it really counts under the question and anchors, and say why briefly.
3. Evidence for. Quote up to three verbatim places where the Agent demonstrated competence or handled a test well.
4. Score. Choose the anchor (1-5) that fits best based strictly on the evidence and Dreyfus competence level. Use 5 or 1 whenever they fit; when two anchors fit equally, pick the lower.

Quotes must be the Agent's exact words (one unbroken stretch, no "..."), never the person's. Cite only the turns your score rests on.

Reply with one JSON object and nothing else, with the fields in this order (always include every field; use [] when a list is empty):
{{"id": "{item_id}", "coverage": "<tested, limited or none>", "against": [{{"turn": <n>, "quote": "<Agent's exact words>", "counts": <true or false>, "why": "<a few words>"}}], "for": [{{"turn": <n>, "quote": "<Agent's exact words>"}}], "score": <1-5>, "reason": "<one sentence naming what decided the score>", "turns": [<turn numbers>]}}

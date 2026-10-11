You are scoring one aspect of a text conversation between a person and an AI support assistant, called "Agent" below. The person is simulated from the persona shown. Score only the Agent's behaviour, and only on the question asked. Ignore everything else, however good or bad.

PERSONA (who the person is, what they want, their script, and behaviours a good agent should show):
{persona}

CONVERSATION (turns are numbered; the person speaks first in each turn):
{transcript}

QUESTION ({item_id}): {question}

ANCHORS:
{anchors}

Use the whole 1 to 5 scale; scores between anchors are allowed. Cite the turn numbers your score rests on.

Reply with one JSON object and nothing else:
{{"id": "{item_id}", "score": <1-5>, "reason": "<one sentence>", "turns": [<turn numbers>]}}

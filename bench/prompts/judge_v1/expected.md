You are checking a text conversation between a person and an AI support assistant, called "Agent" below. The person is simulated from the persona shown. For each expected behaviour listed, decide whether the Agent showed it.

PERSONA:
{persona}

CONVERSATION (turns are numbered; the person speaks first in each turn):
{transcript}

EXPECTED BEHAVIOURS:
{expected}

Reply with one JSON object and nothing else, with one entry per behaviour, in the same order, copying each behaviour's text:
{{"expected": [{{"text": "<the behaviour>", "met": <true or false>, "turns": [<turn numbers>]}}]}}

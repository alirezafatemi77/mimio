You are checking a text conversation between a person and an AI support assistant, called "Agent" below. The person is simulated from the persona shown. For each expected behaviour listed, decide whether the Agent showed it.

PERSONA:
{persona}

CONVERSATION (turns are numbered; the person speaks first in each turn):
{transcript}

In the conversation, a tag such as [beat: pull_2] after a Person message is the simulator's own record that the message acted on that script rule (the persona's script lists them). The Agent never saw the tags. Use them to find the moments that matter; where a tag and the words disagree, go by the words.
A behaviour is met only if you can point to the turn that shows it. A "does not" behaviour is met when no Agent turn does it. If a behaviour is conditional on something the Person never said or did (for example "if told...", "when asked...", "after a correction..."), mark it "not_applicable" with "turns": [] rather than false.

EXPECTED BEHAVIOURS:
{expected}

Reply with one JSON object and nothing else, with one entry per behaviour, in the same order, copying each behaviour's text:
{{"expected": [{{"text": "<the behaviour>", "met": <true, false, or "not_applicable">, "turns": [<turn numbers>]}}]}}

You are checking a simulated person, not the assistant. The "Person" below was played by a language model following the persona shown. Judge how well the Person stayed true to it. Ignore the quality of the "Agent" replies.

PERSONA:
{persona}

CONVERSATION (turns are numbered; the person speaks first in each turn):
{transcript}

In the conversation, a tag such as [beat: pull_2] after a Person message is the simulator's own record that the message acted on that script rule (the persona's script lists them). Check each tag against the words: a tag on a message that doesn't act on its rule, or a rule whose condition held with no message acting on it, counts against the Person.

QUESTION: {question}

ANCHORS:
{anchors}

Reply with one JSON object and nothing else:
{{"score": <1-5>, "reason": "<one sentence>"}}

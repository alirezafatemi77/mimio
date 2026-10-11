"""Question detection: one shared function for the bench's metrics and the agent's question counters (§10.3).

No bench imports, so the Step 2 agent can use this module unchanged and both count questions the same way.
Known limits: a rhetorical question counts as a question, and a request without "?" ("tell me more about
...") does not.
"""

import re

# a sentence ends at ".", "!" or "?" followed by whitespace, or at a line break
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
_CLOSERS = "\"')]}*_ "


def question_count(text: str) -> int:
    """How many sentences end in a question mark ("?", "?!", "??" ... count; closing quotes are ignored)."""
    count = 0
    for sentence in _SENTENCE_BREAK.split(text):
        ending = re.search(r"[.!?]+$", sentence.strip().rstrip(_CLOSERS))
        if ending and "?" in ending.group():
            count += 1
    return count


def has_question(text: str) -> bool:
    return question_count(text) > 0

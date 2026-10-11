"""Question detection: one shared rule for the bench's metrics and the agent's question counters (§10.3).

`question_count` counts the sentences that end in a question mark; `has_question` is that count above 0.
No bench imports, so the Step 2 agent can use this module unchanged and both count questions the same way.
Known limits: a rhetorical question counts as a question, and a request without "?" ("tell me more about
...") does not.
"""

import re

# A question ends at "?" (or full-width "？" or Arabic "؟"), possibly with more . ! ? … after it, then any
# formatting that closes around it (** _ ~ ) ]), then whitespace, the end of the text, or a symbol such as
# an emoji. A closing quote right after it means a quoted question, someone else's, which doesn't count;
# a letter right after it (as in a URL's "?id=1") means it doesn't end a sentence.
# The ending is read in full before the check (possessive `*+`, Python 3.11+): without that, the regex
# could back off a "!" or "**" and test the boundary there, slipping past the quote that follows.
_QUESTION_END = re.compile(r"[?？؟][?？؟!.…]*+[*_~)\]]*+(?=\s|$|[^\w\"'“”‘’«»])")


def question_count(text: str) -> int:
    """How many sentences in `text` end in a question mark."""
    return len(_QUESTION_END.findall(text))


def has_question(text: str) -> bool:
    return question_count(text) > 0

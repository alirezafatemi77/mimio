"""has_question: the one shared question detector, for the bench and (from Step 2) the agent (§10.3)."""

import ast
from pathlib import Path

import pytest

from bench.questions import has_question, question_count


@pytest.mark.parametrize(
    ("text", "count"),
    [
        ("How are you?", 1),
        ("That sounds hard. What happened next?", 1),
        ("What happened? And how did you feel?", 2),
        ("I see.\nWhat would help right now?", 1),
        ("Would you like to try a breathing exercise?\n\n(No pressure.)", 1),
        ("Really?!", 1),
        ("Okay... what now?", 1),
        ('You said "why me?" a lot.', 0),  # a quoted question inside the agent's statement
        ("Take 4.5 slow breaths.", 0),
        ("", 0),
        # known limits (§10.3): a rhetorical question counts, a request without "?" doesn't
        ("Isn't it strange how worry loops? It often does.", 1),
        ("Tell me more about that.", 0),
        # common in model replies
        ("**Would you like to try it?** It takes two minutes.", 1),
        ("(Would you like to try it?) It takes two minutes.", 1),
        ("Want to try it?🙂 It takes two minutes.", 1),
        ("- What helps?\n- What makes it worse?", 2),
        ("你今天感觉怎么样？", 1),
        ("كيف حالك؟", 1),
        # a quoted question is someone else's, with straight or curly quotes alike
        ("You asked “why me?” earlier.", 0),
        ('I wonder "what helps?" most.', 0),
        ("See https://example.com/page?id=1 for more.", 0),
        # the whole ending is read before deciding: no backing off past "!" or "**" to dodge the quote
        ('You said "why me?!" earlier.', 0),
        ("You said “why me??” earlier.", 0),
        ('She asked "why?**" and stopped.', 0),
        ('**"Why me?"** is a hard question.', 0),
        ("**Why me?!** It's a fair question.", 1),
    ],
)
def test_question_count_on_fixed_examples(text: str, count: int) -> None:
    assert question_count(text) == count
    assert has_question(text) is (count > 0)


def test_the_module_has_no_bench_dependencies() -> None:
    # The Step 2 agent imports it unchanged, so bench and agent count questions the same way.
    source = (Path(__file__).parents[1] / "src" / "bench" / "questions.py").read_text()
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {node.module.split(".")[0] for node in ast.walk(ast.parse(source)) if isinstance(node, ast.ImportFrom) and node.module}
    assert imported <= {"re"}

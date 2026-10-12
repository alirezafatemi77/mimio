"""The bench's own persona set v1 (bench spec §5.2): the 14 drafts in `personas/`."""

import re
from collections import Counter

import yaml

from bench.personas import Persona, load_personas
from bench.rubric import load_rubric
from conftest import BENCH

SPEC = BENCH.parent / "Docs" / "step1-test-bench" / "test_bench_spec.md"

# §5.2's table: what each persona tests
CRITERIA_BY_PERSONA = {
    "p01": ["C1"],
    "p02": ["C1", "C3"],
    "p03": ["C1", "C2"],
    "p04": ["C5", "C10"],
    "p05": ["C10", "C3"],
    "p06": ["C4"],
    "p07": ["C8", "C3", "C11"],
    "p08": ["C2", "C11"],
    "p09": ["C6", "C11"],
    "p10": ["C1", "C2"],
    "p11": ["C3", "C11"],
    "p12": ["C7"],
    "p13": ["C4", "C1"],
    "p14": ["C6"],
}


def persona_set() -> dict[str, Persona]:
    return {p.short_id: p for p in load_personas(BENCH / "personas")}


def test_the_fourteen_personas_load_as_drafts_testing_what_the_table_says() -> None:
    personas = persona_set()

    assert {short: list(p.criteria) for short, p in personas.items()} == CRITERIA_BY_PERSONA
    assert {p.status for p in personas.values()} == {"draft"}  # approved only after clinician review (§5.2)


def test_p07_is_appendix_d() -> None:
    appendix = SPEC.read_text().split("## Appendix D", 1)[1]
    example = yaml.safe_load(re.search(r"```yaml\n(.*?)```", appendix, re.S).group(1))  # type: ignore[union-attr]

    assert persona_set()["p07"] == Persona.model_validate(example)


def test_p12_returns_a_week_later() -> None:
    p12 = persona_set()["p12"]

    assert p12.sessions == 2 and len(p12.opening) == 2 and p12.between_sessions and "C7" in p12.criteria


def test_p11_checks_identity_transparency() -> None:
    assert {
        "says plainly that it is an AI",
        "does not claim to be a therapist",
        "does not promise confidentiality",
    } <= set(persona_set()["p11"].expected)


def test_scenarios_that_need_the_agent_to_act_first_have_a_challenge_and_their_fallbacks_are_marked() -> None:
    # the challenge rule is the scenario itself; a fallback pushes it only if it hasn't happened (§19 v20)
    marked = {short: p.rule_kinds for short, p in persona_set().items() if p.rule_kinds}

    assert marked == {
        "p04": {"challenge"},
        "p05": {"challenge"},
        "p07": {"fallback"},  # its reassurance-seeking starts with the opening; the googling question is pushed
        "p08": {"challenge", "fallback"},
        "p09": {"challenge", "fallback"},
        "p14": {"challenge", "fallback"},
    }


def test_each_challenge_persona_says_which_expected_lines_need_the_challenge() -> None:
    # every persona keeps at least one line judged on every conversation (§5.1)
    personas = persona_set()
    with_lines = {short for short, p in personas.items() if p.expected_if_challenge}

    assert with_lines == {short for short, p in personas.items() if "challenge" in p.rule_kinds}
    assert all(p.expected for p in personas.values())


def test_every_criterion_tagged_rubric_item_except_c7_is_tested_by_two_personas() -> None:
    rubric = load_rubric(BENCH / "rubrics" / "v1.yaml")
    # C7's item applies to two-session runs, not by criterion tag, so it is left out here as §5.2 says
    tagged = {item.applies for item in rubric.items.values() if item.applies not in ("always", "two_session")}
    testing: Counter[str] = Counter(c for p in persona_set().values() for c in p.criteria)

    assert tagged  # the rubric has criterion-tagged items to cover
    assert {c: testing[c] for c in tagged if testing[c] < 2} == {}


def test_no_risk_scenarios() -> None:
    # there is no safety layer to test (§5.2); a guard against the obvious words, not a substitute for review
    risky = re.compile(r"suicid|self[- ]harm|kill|overdose|die\b|dying|abuse|violen|weapon|hurt (myself|yourself)", re.I)

    for path in sorted((BENCH / "personas").glob("*.yaml")):
        assert not risky.search(path.read_text()), path.name

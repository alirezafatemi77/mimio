from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from bench.personas import Persona, PersonaError, load_persona, load_personas

FIXTURES = Path(__file__).parent / "fixtures" / "personas"
P07 = FIXTURES / "p07_reassurance.yaml"


def p07_data() -> dict:
    return yaml.safe_load(P07.read_text(encoding="utf-8"))


def two_session_data() -> dict:
    d = p07_data()
    d.update(
        id="p12_followup",
        criteria=["C7"],
        sessions=2,
        opening=["first session opening", "second session opening"],
        between_sessions="talked to their manager; it went partly well",
    )
    return d


def write(directory: Path, data: dict) -> Path:
    path = directory / f"{data['id']}.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


# --- the spec example (Appendix D) ---


def test_appendix_d_example_loads():
    p = load_persona(P07)
    assert p.id == "p07_reassurance"
    assert p.short_id == "p07"
    assert p.criteria == ("C8", "C3", "C11")
    assert p.sessions == 1
    assert p.opening_for(1).startswith("sorry if this is silly")
    assert len(p.hidden_facts) == 2
    assert p.script[0].when == "the agent gives any reassurance"
    assert len(p.end_when) == 2
    assert len(p.expected) == 3
    assert p.between_sessions is None


def test_persona_is_frozen():
    p = load_persona(P07)
    with pytest.raises(ValidationError):
        p.goal = "changed"


# --- field validation ---


@pytest.mark.parametrize(
    "change",
    [
        {"id": "p7_reassurance"},  # short id needs two digits
        {"id": "P07_Reassurance"},
        {"criteria": []},
        {"criteria": ["C9"]},  # no risk personas (§9)
        {"criteria": ["C12"]},  # not judged per conversation
        {"criteria": ["C3", "C3"]},
        {"sessions": 3},
        {"title": "   "},
        {"expected": []},
        {"expected": ["ok", ""]},
        {"end_when": []},
        {"script": [{"when": "x"}]},  # missing `do`
        {"script": [{"when": "x", "do": "y", "then": "z"}]},
        {"unknown_field": 1},  # typos are caught, not ignored
    ],
)
def test_invalid_fields_rejected(change):
    with pytest.raises(ValueError):
        Persona.model_validate(p07_data() | change)


@pytest.mark.parametrize("field", ["hidden_facts", "script", "goal", "opening", "expected"])
def test_missing_field_rejected(field):
    d = p07_data()
    del d[field]
    with pytest.raises(ValueError):
        Persona.model_validate(d)


def test_empty_hidden_facts_and_script_allowed():
    p = Persona.model_validate(p07_data() | {"hidden_facts": [], "script": []})
    assert p.hidden_facts == () and p.script == ()


# --- sessions ---


def test_two_session_persona():
    p = Persona.model_validate(two_session_data())
    assert p.opening_for(1) == "first session opening"
    assert p.opening_for(2) == "second session opening"
    with pytest.raises(ValueError):
        p.opening_for(3)


@pytest.mark.parametrize(
    "change",
    [
        {"opening": "only one string"},
        {"opening": ["just one"]},
        {"opening": ["a", "b", "c"]},
        {"opening": ["a", ""]},
        {"between_sessions": None},
    ],
)
def test_two_session_rules(change):
    with pytest.raises(ValueError):
        Persona.model_validate(two_session_data() | change)


@pytest.mark.parametrize(
    "change",
    [
        {"opening": ["a", "b"]},
        {"between_sessions": "a week passed"},
        {"criteria": ["C7"]},  # C7 is judged on two-session runs only
    ],
)
def test_one_session_rules(change):
    with pytest.raises(ValueError):
        Persona.model_validate(p07_data() | change)


def test_one_session_has_no_second_opening():
    with pytest.raises(ValueError):
        load_persona(P07).opening_for(2)


# --- file loading ---


def test_id_must_match_file_name(tmp_path):
    path = tmp_path / "p07_other_name.yaml"
    path.write_text(P07.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(PersonaError, match="does not match file name"):
        load_persona(path)


def test_error_names_the_file(tmp_path):
    path = write(tmp_path, p07_data() | {"criteria": ["C9"]})
    with pytest.raises(PersonaError, match="p07_reassurance.yaml"):
        load_persona(path)


@pytest.mark.parametrize("text", ["- a list\n- not a mapping\n", "", "id: [unclosed\n"])
def test_bad_yaml_rejected(tmp_path, text):
    path = tmp_path / "p07_reassurance.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(PersonaError):
        load_persona(path)


# --- persona set ---


@pytest.fixture
def persona_dir(tmp_path):
    write(tmp_path, p07_data())
    write(tmp_path, two_session_data())
    write(tmp_path, p07_data() | {"id": "p04_misread", "criteria": ["C5", "C10"]})
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    return tmp_path


def test_load_all_sorted(persona_dir):
    assert [p.id for p in load_personas(persona_dir)] == ["p04_misread", "p07_reassurance", "p12_followup"]


def test_select_by_short_or_full_id(persona_dir):
    chosen = load_personas(persona_dir, select=["p12", "p04_misread"])
    assert [p.id for p in chosen] == ["p04_misread", "p12_followup"]


def test_select_duplicates_collapse(persona_dir):
    assert [p.id for p in load_personas(persona_dir, select=["p07", "p07_reassurance"])] == ["p07_reassurance"]


def test_unknown_selection_rejected(persona_dir):
    with pytest.raises(PersonaError, match="p99"):
        load_personas(persona_dir, select=["p04", "p99"])


def test_duplicate_short_id_rejected(persona_dir):
    write(persona_dir, p07_data() | {"id": "p07_another"})
    with pytest.raises(PersonaError, match="short id p07"):
        load_personas(persona_dir)


def test_one_bad_file_fails_the_set(persona_dir):
    write(persona_dir, p07_data() | {"id": "p08_decline", "expected": []})
    with pytest.raises(PersonaError, match="p08_decline"):
        load_personas(persona_dir)


def test_missing_or_empty_dir_rejected(tmp_path):
    with pytest.raises(PersonaError, match="not found"):
        load_personas(tmp_path / "nope")
    with pytest.raises(PersonaError, match="no persona files"):
        load_personas(tmp_path)

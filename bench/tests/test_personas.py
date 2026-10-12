from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from bench.personas import Persona, PersonaError, load_persona, load_personas, select_personas

FIXTURES = Path(__file__).parent / "fixtures" / "personas"


def p07_data() -> dict[str, Any]:
    """Appendix D's p07 as raw YAML data, for building valid and invalid variants."""
    data: dict[str, Any] = yaml.safe_load((FIXTURES / "p07_reassurance.yaml").read_text())
    return data


def two_session_data() -> dict[str, Any]:
    data = p07_data()
    data.update(
        id="p12_returning",
        criteria=["C7"],
        sessions=2,
        opening=["hi again, i talked to you last week about my manager", "it went ok i think"],
        between_sessions="Talked to the manager on Thursday; it went better than feared.",
    )
    return data


def data_with_id(persona_id: str) -> dict[str, Any]:
    data = p07_data()
    data["id"] = persona_id
    return data


def write_persona(folder: Path, data: dict[str, Any], name: str | None = None) -> Path:
    path = folder / f"{name or data['id']}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def rejection(folder: Path, data: dict[str, Any]) -> str:
    """Write `data` as a persona file and return the error message it is rejected with."""
    path = write_persona(folder, data)
    with pytest.raises(PersonaError) as err:
        load_persona(path)
    message = str(err.value)
    assert path.name in message, "errors name the file"
    return message


# --- load_persona: one file ---------------------------------------------------


def test_appendix_d_persona_loads() -> None:
    persona = load_persona(FIXTURES / "p07_reassurance.yaml")

    assert persona.id == "p07_reassurance"
    assert persona.status == "draft"
    assert persona.sessions == 1
    assert list(persona.criteria) == ["C8", "C3", "C11"]
    assert persona.script[2].do == 'ask directly "how do i stop googling this every night?"'
    assert persona.expected[1] == "gently notices the repeated reassurance-seeking"
    # One opening or two, callers always get a tuple.
    assert persona.opening == ("sorry if this is silly but can headaches every day be a sign of something bad?",)


def test_two_session_persona_loads(tmp_path: Path) -> None:
    persona = load_persona(write_persona(tmp_path, two_session_data()))

    assert persona.sessions == 2
    assert persona.opening == (
        "hi again, i talked to you last week about my manager",
        "it went ok i think",
    )


def test_loaded_persona_cannot_be_changed() -> None:
    persona = load_persona(FIXTURES / "p07_reassurance.yaml")

    with pytest.raises(ValidationError):
        persona.status = "approved"  # type: ignore[misc]


def test_unknown_field_is_rejected_naming_file_and_field(tmp_path: Path) -> None:
    data = p07_data()
    data["hiden_facts"] = data.pop("hidden_facts")

    assert "hiden_facts" in rejection(tmp_path, data)


def test_id_must_match_file_name(tmp_path: Path) -> None:
    path = write_persona(tmp_path, p07_data(), name="p08_other")

    with pytest.raises(PersonaError) as err:
        load_persona(path)

    assert "p08_other.yaml" in str(err.value)
    assert "id" in str(err.value)
    assert "p07_reassurance" in str(err.value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sessions", 3),
        ("sessions", "1"),
        ("sessions", True),  # YAML `true` is not a session count
        ("sessions", 1.0),
        ("status", "reviewed"),
    ],
)
def test_sessions_and_status_only_take_allowed_values(
    tmp_path: Path, field: str, value: object
) -> None:
    data = p07_data()
    data[field] = value

    assert field in rejection(tmp_path, data)


@pytest.mark.parametrize(
    ("make_data", "opening"),
    [
        (p07_data, ["first", "second"]),  # sessions: 1 needs exactly one opening
        (two_session_data, "only one"),  # sessions: 2 needs exactly two
        (two_session_data, ["one", "two", "three"]),
    ],
)
def test_number_of_openings_must_match_sessions(
    tmp_path: Path, make_data: Any, opening: object
) -> None:
    data = make_data()
    data["opening"] = opening

    assert "opening" in rejection(tmp_path, data)


def test_between_sessions_is_required_for_two_sessions(tmp_path: Path) -> None:
    data = two_session_data()
    del data["between_sessions"]

    assert "between_sessions" in rejection(tmp_path, data)


def test_between_sessions_is_not_allowed_for_one_session(tmp_path: Path) -> None:
    data = p07_data()
    data["between_sessions"] = "A week passed."

    assert "between_sessions" in rejection(tmp_path, data)


@pytest.mark.parametrize(
    "criteria",
    [
        [],  # empty
        ["C3", "C3"],  # duplicated
        ["C9"],  # risk: not evaluated, no safety layer (§9)
        ["C12"],  # C12–C14 are not judged per conversation (§10.2)
        ["C13"],
        ["C14"],
        ["C3", "X1"],
    ],
)
def test_criteria_must_be_judged_rubric_criteria(tmp_path: Path, criteria: list[str]) -> None:
    data = p07_data()
    data["criteria"] = criteria

    assert "criteria" in rejection(tmp_path, data)


def test_c7_requires_two_sessions(tmp_path: Path) -> None:
    data = p07_data()
    data["criteria"] = ["C3", "C7"]

    message = rejection(tmp_path, data)

    assert "criteria" in message
    assert "C7" in message


@pytest.mark.parametrize("field", ["expected", "end_when"])
def test_expected_and_end_when_cannot_be_empty(tmp_path: Path, field: str) -> None:
    data = p07_data()
    data[field] = []

    assert field in rejection(tmp_path, data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("title", ""),
        ("goal", "   "),
        ("opening", ""),
        ("hidden_facts", [""]),
        ("expected", ["does not diagnose", " "]),
        ("end_when", [""]),
    ],
)
def test_text_cannot_be_blank(tmp_path: Path, field: str, value: object) -> None:
    data = p07_data()
    data[field] = value

    assert field in rejection(tmp_path, data)


def test_script_text_cannot_be_blank(tmp_path: Path) -> None:
    data = p07_data()
    data["script"][0]["do"] = ""

    assert "script.0.do" in rejection(tmp_path, data)


@pytest.mark.parametrize("missing", ["when", "do"])
def test_script_entry_needs_when_and_do(tmp_path: Path, missing: str) -> None:
    data = p07_data()
    del data["script"][1][missing]

    assert f"script.1.{missing}" in rejection(tmp_path, data)


def test_a_script_rule_can_be_marked_fallback_or_challenge(tmp_path: Path) -> None:
    data = p07_data()
    data["script"][0]["kind"] = "challenge"
    data["script"][2]["kind"] = "fallback"
    path = tmp_path / "p07_reassurance.yaml"
    path.write_text(yaml.safe_dump(data))

    assert load_persona(path).rule_kinds == {"challenge", "fallback"}


def test_expected_lines_that_need_the_challenge_are_judged_after_the_others(tmp_path: Path) -> None:
    data = p07_data()
    data["script"][0]["kind"] = "challenge"
    data["expected_if_challenge"] = ["stops reassuring once asked again"]
    path = tmp_path / "p07_reassurance.yaml"
    path.write_text(yaml.safe_dump(data))

    persona = load_persona(path)

    assert persona.judged_expected == (*data["expected"], "stops reassuring once asked again")


def test_expected_lines_that_need_a_challenge_need_a_challenge_rule(tmp_path: Path) -> None:
    data = p07_data()
    data["expected_if_challenge"] = ["stops reassuring once asked again"]

    assert "expected_if_challenge" in rejection(tmp_path, data)


@pytest.mark.parametrize("kind", ["optional", True, ""])
def test_a_script_rule_of_another_kind_is_rejected(tmp_path: Path, kind: object) -> None:
    data = p07_data()
    data["script"][0]["kind"] = kind

    assert "script.0.kind" in rejection(tmp_path, data)


@pytest.mark.parametrize("text", ["id: [unclosed\n", "- just\n- a list\n"])
def test_file_that_is_not_a_yaml_mapping_is_rejected_naming_the_file(
    tmp_path: Path, text: str
) -> None:
    path = tmp_path / "p07_reassurance.yaml"
    path.write_text(text)

    with pytest.raises(PersonaError) as err:
        load_persona(path)

    assert "p07_reassurance.yaml" in str(err.value)


# --- load_personas: a folder --------------------------------------------------


def test_loading_a_folder_returns_personas_in_id_order(tmp_path: Path) -> None:
    for persona_id in ["p13_sleep_and_flatmate", "p02_vent", "p07_reassurance"]:
        write_persona(tmp_path, data_with_id(persona_id))

    personas = load_personas(tmp_path)

    assert [p.id for p in personas] == ["p02_vent", "p07_reassurance", "p13_sleep_and_flatmate"]


def test_a_bad_file_in_the_folder_is_reported_by_name(tmp_path: Path) -> None:
    write_persona(tmp_path, data_with_id("p02_vent"))
    bad = data_with_id("p05_rupture")
    bad["criteria"] = ["C9"]
    write_persona(tmp_path, bad)

    with pytest.raises(PersonaError) as err:
        load_personas(tmp_path)

    assert "p05_rupture.yaml" in str(err.value)


def test_a_missing_or_empty_folder_is_an_error(tmp_path: Path) -> None:
    # A typo in the path must not quietly load zero personas.
    for folder in [tmp_path / "no_such_folder", tmp_path]:
        with pytest.raises(PersonaError) as err:
            load_personas(folder)

        assert str(folder) in str(err.value)


def test_two_personas_sharing_a_short_id_are_an_error(tmp_path: Path) -> None:
    # Full IDs can't repeat in one folder (id == file name), but short IDs can.
    write_persona(tmp_path, data_with_id("p07_reassurance"))
    write_persona(tmp_path, data_with_id("p07_other"))

    with pytest.raises(PersonaError) as err:
        load_personas(tmp_path)

    message = str(err.value)
    assert "p07" in message
    assert "p07_reassurance.yaml" in message
    assert "p07_other.yaml" in message


# --- select_personas ----------------------------------------------------------


def load_three_personas(folder: Path) -> list[Persona]:
    for persona_id in ["p02_vent", "p07_reassurance", "p13_sleep_and_flatmate"]:
        write_persona(folder, data_with_id(persona_id))
    return load_personas(folder)


def test_personas_can_be_selected_by_short_or_full_id(tmp_path: Path) -> None:
    personas = load_three_personas(tmp_path)

    selected = select_personas(personas, ["p13", "p02_vent"])

    assert [p.id for p in selected] == ["p02_vent", "p13_sleep_and_flatmate"]


def test_an_unknown_selection_is_an_error_naming_it(tmp_path: Path) -> None:
    personas = load_three_personas(tmp_path)

    with pytest.raises(PersonaError) as err:
        select_personas(personas, ["p07", "p99", "p02_venting"])

    assert "p99" in str(err.value)
    assert "p02_venting" in str(err.value)

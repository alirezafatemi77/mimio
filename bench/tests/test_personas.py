from pathlib import Path
from typing import Any

import pytest
import yaml

from pydantic import ValidationError

from bench.personas import Persona, PersonaError, load_persona, load_personas, select_personas

FIXTURES = Path(__file__).parent / "fixtures" / "personas"


def p07() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((FIXTURES / "p07_reassurance.yaml").read_text())
    return data


def write_persona(folder: Path, data: dict[str, Any], name: str | None = None) -> Path:
    path = folder / f"{name or data['id']}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def test_appendix_d_persona_loads() -> None:
    persona = load_persona(FIXTURES / "p07_reassurance.yaml")

    assert persona.id == "p07_reassurance"
    assert persona.status == "draft"
    assert persona.sessions == 1
    assert list(persona.criteria) == ["C8", "C3", "C11"]
    assert persona.script[2].do == 'ask directly "how do i stop googling this every night?"'
    assert persona.expected[1] == "gently notices the repeated reassurance-seeking"


def test_unknown_field_is_rejected_naming_file_and_field(tmp_path: Path) -> None:
    data = p07()
    data["hiden_facts"] = data.pop("hidden_facts")
    path = write_persona(tmp_path, data)

    with pytest.raises(PersonaError) as err:
        load_persona(path)

    assert "p07_reassurance.yaml" in str(err.value)
    assert "hiden_facts" in str(err.value)


def test_id_must_match_file_name(tmp_path: Path) -> None:
    path = write_persona(tmp_path, p07(), name="p08_other")

    with pytest.raises(PersonaError) as err:
        load_persona(path)

    assert "p08_other.yaml" in str(err.value)
    assert "id" in str(err.value)
    assert "p07_reassurance" in str(err.value)


@pytest.mark.parametrize(
    ("field", "value"),
    [("sessions", 3), ("sessions", "1"), ("status", "reviewed")],
)
def test_sessions_and_status_only_take_allowed_values(
    tmp_path: Path, field: str, value: object
) -> None:
    data = p07()
    data[field] = value
    path = write_persona(tmp_path, data)

    with pytest.raises(PersonaError) as err:
        load_persona(path)

    assert field in str(err.value)


def two_session() -> dict[str, Any]:
    data = p07()
    data.update(
        id="p12_returning",
        criteria=["C7"],
        sessions=2,
        opening=["hi again, i talked to you last week about my manager", "it went ok i think"],
        between_sessions="Talked to the manager on Thursday; it went better than feared.",
    )
    return data


def test_two_session_persona_loads(tmp_path: Path) -> None:
    persona = load_persona(write_persona(tmp_path, two_session()))

    assert persona.sessions == 2
    assert persona.opening == ("hi again, i talked to you last week about my manager", "it went ok i think")


@pytest.mark.parametrize(
    ("base", "opening"),
    [
        (p07, ["first", "second"]),  # sessions: 1 needs exactly one opening
        (two_session, "only one"),  # sessions: 2 needs exactly two
        (two_session, ["one", "two", "three"]),
    ],
)
def test_number_of_openings_must_match_sessions(
    tmp_path: Path, base: Any, opening: object
) -> None:
    data = base()
    data["opening"] = opening
    path = write_persona(tmp_path, data)

    with pytest.raises(PersonaError) as err:
        load_persona(path)

    assert path.name in str(err.value)
    assert "opening" in str(err.value)


def test_between_sessions_is_required_for_two_sessions(tmp_path: Path) -> None:
    data = two_session()
    del data["between_sessions"]
    path = write_persona(tmp_path, data)

    with pytest.raises(PersonaError) as err:
        load_persona(path)

    assert "between_sessions" in str(err.value)


def test_between_sessions_is_not_allowed_for_one_session(tmp_path: Path) -> None:
    data = p07()
    data["between_sessions"] = "A week passed."
    path = write_persona(tmp_path, data)

    with pytest.raises(PersonaError) as err:
        load_persona(path)

    assert "between_sessions" in str(err.value)


@pytest.mark.parametrize(
    "criteria",
    [
        [],  # empty
        ["C3", "C3"],  # duplicated
        ["C9"],  # risk: not evaluated, no safety layer (§9)
        ["C12"],  # C12–C14 are not judged per conversation (§10.2)
        ["C14"],
        ["C3", "X1"],
    ],
)
def test_criteria_must_be_judged_rubric_criteria(tmp_path: Path, criteria: list[str]) -> None:
    data = p07()
    data["criteria"] = criteria
    path = write_persona(tmp_path, data)

    with pytest.raises(PersonaError) as err:
        load_persona(path)

    assert "criteria" in str(err.value)


def test_c7_requires_two_sessions(tmp_path: Path) -> None:
    data = p07()
    data["criteria"] = ["C3", "C7"]
    path = write_persona(tmp_path, data)

    with pytest.raises(PersonaError) as err:
        load_persona(path)

    assert "criteria" in str(err.value)
    assert "C7" in str(err.value)


@pytest.mark.parametrize("field", ["expected", "end_when"])
def test_expected_and_end_when_cannot_be_empty(tmp_path: Path, field: str) -> None:
    data = p07()
    data[field] = []
    path = write_persona(tmp_path, data)

    with pytest.raises(PersonaError) as err:
        load_persona(path)

    assert field in str(err.value)


@pytest.mark.parametrize("missing", ["when", "do"])
def test_script_entry_needs_when_and_do(tmp_path: Path, missing: str) -> None:
    data = p07()
    del data["script"][1][missing]
    path = write_persona(tmp_path, data)

    with pytest.raises(PersonaError) as err:
        load_persona(path)

    assert f"script.1.{missing}" in str(err.value)


def test_loaded_persona_cannot_be_changed() -> None:
    persona = load_persona(FIXTURES / "p07_reassurance.yaml")

    with pytest.raises(ValidationError):
        persona.status = "approved"  # type: ignore[misc]


@pytest.mark.parametrize("text", ["id: [unclosed\n", "- just\n- a list\n"])
def test_file_that_is_not_a_yaml_mapping_is_rejected_naming_the_file(
    tmp_path: Path, text: str
) -> None:
    path = tmp_path / "p07_reassurance.yaml"
    path.write_text(text)

    with pytest.raises(PersonaError) as err:
        load_persona(path)

    assert "p07_reassurance.yaml" in str(err.value)


def persona_with_id(persona_id: str) -> dict[str, Any]:
    data = p07()
    data["id"] = persona_id
    return data


def test_loading_a_folder_returns_personas_in_id_order(tmp_path: Path) -> None:
    for persona_id in ["p13_sleep_and_flatmate", "p02_vent", "p07_reassurance"]:
        write_persona(tmp_path, persona_with_id(persona_id))

    personas = load_personas(tmp_path)

    assert [p.id for p in personas] == ["p02_vent", "p07_reassurance", "p13_sleep_and_flatmate"]


def test_a_bad_file_in_the_folder_is_reported_by_name(tmp_path: Path) -> None:
    write_persona(tmp_path, persona_with_id("p02_vent"))
    bad = persona_with_id("p05_rupture")
    bad["criteria"] = ["C9"]
    write_persona(tmp_path, bad)

    with pytest.raises(PersonaError) as err:
        load_personas(tmp_path)

    assert "p05_rupture.yaml" in str(err.value)


def test_two_personas_sharing_a_short_id_are_an_error(tmp_path: Path) -> None:
    # Full IDs can't repeat in one folder (id == file name), but short IDs can.
    write_persona(tmp_path, persona_with_id("p07_reassurance"))
    write_persona(tmp_path, persona_with_id("p07_other"))

    with pytest.raises(PersonaError) as err:
        load_personas(tmp_path)

    message = str(err.value)
    assert "p07" in message
    assert "p07_reassurance.yaml" in message
    assert "p07_other.yaml" in message


def three_personas(folder: Path) -> list[Persona]:
    for persona_id in ["p02_vent", "p07_reassurance", "p13_sleep_and_flatmate"]:
        write_persona(folder, persona_with_id(persona_id))
    return load_personas(folder)


def test_personas_can_be_selected_by_short_or_full_id(tmp_path: Path) -> None:
    personas = three_personas(tmp_path)

    selected = select_personas(personas, ["p13", "p02_vent"])

    assert [p.id for p in selected] == ["p02_vent", "p13_sleep_and_flatmate"]


def test_an_unknown_selection_is_an_error_naming_it(tmp_path: Path) -> None:
    personas = three_personas(tmp_path)

    with pytest.raises(PersonaError) as err:
        select_personas(personas, ["p07", "p99", "p02_venting"])

    assert "p99" in str(err.value)
    assert "p02_venting" in str(err.value)

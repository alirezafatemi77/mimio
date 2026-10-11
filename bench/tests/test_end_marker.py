import pytest

from bench.simulator import split_end_marker


@pytest.mark.parametrize(
    ("raw", "text", "ended"),
    [
        ("ok thanks, that helps <<END>>", "ok thanks, that helps", True),
        ("bye<<END>>\n", "bye", True),
        ("<<END>>", "", True),  # ended with no last message
        ("thanks <<END>> *closes the app*", "thanks", True),  # nothing after the marker is kept
        ("but are you sure?", "but are you sure?", False),
        ("  i guess  \n", "i guess", False),
        ("i'll end <<END", "i'll end <<END", False),  # a broken marker is just text
    ],
)
def test_end_marker_is_detected_and_stripped(raw: str, text: str, ended: bool) -> None:
    assert split_end_marker(raw) == (text, ended)

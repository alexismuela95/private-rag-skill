"""The exact values must follow the text that was found, and never pass to a reader without permission."""
from pathlib import Path

import index

F1 = Path(__file__).resolve().parents[1] / "examples" / "f1"


def test_the_prompt_includes_the_exact_values_of_the_pieces_found():
    reader = index.Reader(F1, "engineer")
    found = reader.search("front wing", 3, "words")
    place = next(n for n, p in enumerate(found, 1) if p["id"] == "car-setup.md#Wings")
    assert f"- angle, front wing: 24.5 degrees [{place}]" in index.prompt("?", found, reader.facts)


def test_a_value_of_a_piece_that_was_not_found_is_not_included():
    reader = index.Reader(F1, "engineer")
    found = [p for p in reader.pieces if p["id"] == "car-setup.md#Brakes"]
    text = index.prompt("?", found, reader.facts)
    assert "56.5 %" in text and "24.5" not in text


def test_a_piece_with_the_same_name_in_another_level_does_not_bring_its_values():
    facts = [{"level": "engineer", "source": "a.md#x", "name": "secret", "item": "x", "value": "7", "unit": "mm"}]
    found = [{"level": "public", "id": "a.md#x", "file": "a.md", "place": "x", "text": "open"}]
    assert index.written_in(facts, found) == [] and "secret" not in index.prompt("?", found, facts)


def test_no_reader_receives_values_of_a_higher_level():
    for level, permitted in (("public", {"public"}), ("team", {"public", "team"})):
        reader = index.Reader(F1, level)
        assert {f["level"] for f in reader.facts_of(reader.pieces)} <= permitted

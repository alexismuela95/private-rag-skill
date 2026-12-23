"""Failures found when another model tried to break the fixes of test_audit.py."""
import pytest

import check
import index
import rag
import reading


def test_a_sentence_is_compared_by_complete_words(tmp_path):
    rag.init(tmp_path / "p", ["public", "boss"])
    documents = tmp_path / "p" / "documents"
    (documents / "public" / "a.md").write_text("# Study\nWhen the plan is in placebos or trials, we wait.\n", encoding="utf-8")
    (documents / "boss" / "b.md").write_text("# Ops\nThe plan is in place.\n", encoding="utf-8")
    assert check.repeated(tmp_path / "p") == []


@pytest.mark.parametrize("config", [
    '{"levels": ["", "boss"], "model": "m"}', '{"levels": ["../boss", "boss"], "model": "m"}', '{"levels": ["a", "a"], "model": "m"}',
    '{"levels": ["a"], "model": "m", "search_by": ["both"]}', '{"levels": ["a"], "model": "m", "search_by": null}',
])
def test_wrong_levels_or_search_method_stop(tmp_path, config):
    (tmp_path / "rag.json").write_text(config, encoding="utf-8")
    with pytest.raises(SystemExit, match="rag.json"):
        index.settings(tmp_path)


@pytest.mark.parametrize("value, text, written", [
    ("1.5", "density 1.5e6", False), ("10", "force 10e3 N", False), ("2.5", "tolerance 2.5E-4", False), ("1.5e6", "density 1.5e6", True), ("5", "1e+5 cells", False), ("5", "3+5 bolts", True),
    ("14", "code A1-14", False), ("1", "norm EN-1992-1-1", False), ("12", "ASTM-D1557-12", False),
    ("90", "from 80-90", True), ("10", "10 euros", True), ("10", "10euros", True), ("14", "code GB-14, limit 14 kN", True),
])
def test_scientific_numbers_and_codes(value, text, written):
    assert reading.is_written(value, text) is written


def test_blocks_of_code_open_and_close_as_in_markdown():
    places = [place for place, _ in reading.split_headings("# Intro\n```cmd``` runs the tool.\n# Results\nx\n")]
    assert places == ["start", "Intro", "Results"]
    places = [place for place, _ in reading.split_headings("```markdown\n```python\n# No\n```\n# Yes\nx\n")]
    assert places == ["start", "Yes"]


def test_a_source_has_only_one_meaning(tmp_path):
    (tmp_path / "a.md").write_text("# A\n" + "w " * 300 + "\n# A/2\nlimit 99\n", encoding="utf-8")
    facts, pieces = tmp_path / "facts.csv", reading.read_level(tmp_path)
    facts.write_text("name,item,value,unit,source\nx,y,99,u,a.md#A/2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="is not in"):
        reading.read_facts(tmp_path, pieces)
    facts.write_text("name,item,value,unit,source\nx,y,99,u,a.md#A/2'\n", encoding="utf-8")
    assert len(reading.read_facts(tmp_path, pieces)) == 1


@pytest.mark.parametrize("restricted", [
    "Note: the chief earns 1250 dollars.", 'They said "hello." The chief earns 1250 dollars.', "The chief earns: 1250 dollars.",
])
def test_a_copied_sentence_is_found_after_a_colon_or_a_quote(tmp_path, restricted):
    rag.init(tmp_path / "p", ["public", "boss"])
    documents = tmp_path / "p" / "documents"
    (documents / "public" / "a.md").write_text("# News\nWe open today. The chief earns 1250 dollars. Welcome.\n", encoding="utf-8")
    (documents / "boss" / "b.md").write_text(f"# Pay\n{restricted}\n", encoding="utf-8")
    assert check.repeated(tmp_path / "p") == ["boss/b.md#Pay is also in public/a.md#News"]

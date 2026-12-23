"""One test for each failure found when other models tried to break the skill."""
import json
from pathlib import Path

import numpy as np
import pytest

import check
import index
import model
import rag
import reading

F1 = Path(__file__).resolve().parents[1] / "examples" / "f1"


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    def encode(texts, name):
        return np.array([[len(t) % 7 + 1, len(t) % 5 + 1, 1] for t in texts], dtype=np.float32) if texts else np.zeros((0, 0))
    monkeypatch.setattr(model, "encode", encode)


@pytest.fixture
def project(tmp_path):
    def create(documents: dict[str, str], golden: str = "", levels=("public", "team", "boss")) -> Path:
        path = tmp_path / "p"
        rag.init(path, list(levels))
        for name, text in documents.items():
            (path / "documents" / name).write_text(text, encoding="utf-8")
        (path / "golden.csv").write_text("question,kind,level,answer\n" + golden, encoding="utf-8")
        return path
    return create


def leak(path: Path, source: str, target: str) -> str:
    """Put the last piece of a level in the index of another one."""
    a, b = path / "index" / source, path / "index" / target
    piece = json.loads((a / "pieces.json").read_text(encoding="utf-8"))["pieces"][-1]
    data = json.loads((b / "pieces.json").read_text(encoding="utf-8"))
    data["pieces"].append(piece)
    (b / "pieces.json").write_text(json.dumps(data), encoding="utf-8")
    np.save(b / "vectors.npy", np.vstack([np.load(b / "vectors.npy"), -np.load(a / "vectors.npy")[-1:]]))
    return piece["id"]


THREE = {"public/a.md": "# A\nopen text\n", "team/t.md": "# T\nplan lap\n", "boss/b.md": "# B\nsalary 9000\n"}
ASK_ALL = "plan,meaning,team,t.md#T\nsalary,meaning,boss,b.md#B\n"


# --- the check of the levels

def test_a_leak_is_found_without_a_question_about_it(project, capsys):
    path = project(THREE, "plan,meaning,team,t.md#T\n")
    index.build(path)
    leak(path, "boss", "team")
    with pytest.raises(SystemExit):
        check.main(path)
    assert "LEAK  team: b.md#B" in capsys.readouterr().out


def test_a_leak_is_found_in_a_large_index(project, capsys):
    many = "".join(f"# N{i}\nThe rain rule number {i}.\n" for i in range(200))
    path = project({**THREE, "public/a.md": many, "boss/z.md": "# Z\ncode ZEBRA-99\n"}, "rain rule,meaning,team,t.md#T\nrain,meaning,boss,b.md#B\n")
    index.build(path)
    leak(path, "boss", "public")
    with pytest.raises(SystemExit):
        check.main(path)
    out = capsys.readouterr().out
    assert "LEAK  public: z.md#Z" in out and "LEAK  team: z.md#Z" in out


def test_a_restricted_level_without_questions_is_not_proved(project):
    path = project(THREE, "plan,meaning,team,t.md#T\n")
    index.build(path)
    with pytest.raises(SystemExit, match="NOT PROVED.*boss"):
        check.main(path)


def test_an_empty_open_level_is_not_proved(project):
    path = project({k: v for k, v in THREE.items() if "public" not in k}, ASK_ALL)
    index.build(path)
    with pytest.raises(SystemExit, match="NOT PROVED.*public"):
        check.main(path)


def test_a_correct_project_passes(project):
    path = project(THREE, ASK_ALL)
    index.build(path)
    check.main(path)


@pytest.mark.parametrize("open_text", [
    "The shop opens on Monday. The chief earns 1250 dollars per month. Bring a friend.",
    "The shop opens on Monday. the CHIEF earns 1250\ndollars per month! Bring a friend.",
])
def test_a_restricted_sentence_inside_an_open_section_is_reported(project, open_text):
    path = project({"public/a.md": f"# News\n{open_text}\n", "boss/s.md": "# Pay\nInternal. The chief earns 1250 dollars per month.\n"})
    assert check.repeated(path) == ["boss/s.md#Pay is also in public/a.md#News"]


# --- exact values

@pytest.mark.parametrize("value, text, written", [
    ("10", "a bolt of 10mm", True), ("5", "5kg of salt", True), ("24", "24kN/m", True), ("4", "at 4\u00b0C", True), ("5", "5% of it", True),
    ("90", "range 80-90", True), ("5", "a total of 5.", True), ("5", "5, 6 and 7", True), ("1.250", "1.250 t", True),
    ("1 250", "1\u00a0250 t", True), ("-5", "at -5 C", True), ("7:30", "at 7:30 h", True),
    ("14", "code GB-14", False), ("250", "1\u00a0250 t", False), ("250", "1'250 t", False), ("1", "1\u00a0250 t", False),
    ("5", "at -5 C", False), ("5", "15 or 0.5 or 5.1 or 1,5", False), ("2", "CO2", False), ("two", "twofold", False),
])
def test_a_value_is_the_complete_number_with_or_without_unit(tmp_path, value, text, written):
    (tmp_path / "a.md").write_text(f"# T\n{text}\n", encoding="utf-8")
    (tmp_path / "facts.csv").write_text(f'name,item,value,unit,source\nx,y,"{value}",u,a.md#T\n', encoding="utf-8")
    pieces = reading.read_level(tmp_path)
    if written:
        assert len(reading.read_facts(tmp_path, pieces)) == 1
    else:
        with pytest.raises(SystemExit, match="is not in"):
            reading.read_facts(tmp_path, pieces)


def test_a_value_can_cite_a_part_of_a_long_section(tmp_path):
    (tmp_path / "a.md").write_text("# L\n" + "w " * 300 + "99.5 mm\n", encoding="utf-8")
    facts = tmp_path / "facts.csv"
    facts.write_text("name,item,value,unit,source\nx,y,99.5,mm,a.md#L/2\n", encoding="utf-8")
    pieces = reading.read_level(tmp_path)
    assert len(reading.read_facts(tmp_path, pieces)) == 1
    facts.write_text("name,item,value,unit,source\nx,y,99.5,mm,a.md#L/1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="is not in"):
        reading.read_facts(tmp_path, pieces)


# --- citations

def test_identifiers_are_never_repeated(tmp_path):
    (tmp_path / "a.md").write_text("# A/2\nshort\n# A\n" + "w " * 400 + "\n# A\nx\n# A (2)\ny\n", encoding="utf-8")
    ids = [p["id"] for p in reading.read_level(tmp_path)]
    assert len(ids) == len(set(ids)) == 5


def test_markdown_headings(tmp_path):
    (tmp_path / "a.md").write_text("# Closed ##\none\n###### Deep\ntwo\n# C#\nthree\n#hashtag\n", encoding="utf-8")
    assert [(p["place"], p["text"]) for p in reading.read_level(tmp_path)] == [("Closed", "one"), ("Deep", "two"), ("C#", "three #hashtag")]


# --- clear messages

@pytest.mark.parametrize("config", ['{"levels": ["public"]}', '{"model": "m"}', '{"levels": "public", "model": "m"}', '{"levels": [], "model": "m"}', "{", "[]"])
def test_a_wrong_configuration_stops(tmp_path, config):
    (tmp_path / "rag.json").write_text(config, encoding="utf-8")
    with pytest.raises(SystemExit, match="rag.json"):
        index.settings(tmp_path)


@pytest.mark.parametrize("golden", ["q,m,public,a.md#A\nq,m,public,a.md#A\n", ",m,public,a.md#A\n", "  ,rejection,public,\n"])
def test_repeated_or_empty_golden_questions_stop(project, golden):
    with pytest.raises(SystemExit, match="golden.csv"):
        check.golden(project(THREE, golden))


def test_the_published_numbers_of_the_example_stay_the_same():
    asked, seen, bad = check.leaks(F1)
    assert (asked, seen, bad) == (24, 1345, [])

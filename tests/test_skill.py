"""Reading, search and permissions, without a database and without the language model."""
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

import check
import index
import model
import rag
import reading

ROOT = Path(__file__).resolve().parents[1]
F1 = ROOT / "examples" / "f1"
LEVELS = ["public", "team", "engineer"]


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    """The saved vectors must be enough for the example."""
    def encode(texts, name):
        assert not texts, f"these texts have no saved vector: {texts[:2]}"
        return np.zeros((0, 0), dtype=np.float32)
    monkeypatch.setattr(model, "encode", encode)


@pytest.fixture
def copy(tmp_path):
    return Path(shutil.copytree(F1, tmp_path / "f1"))


def fake(texts, name):
    """Vectors good enough for tests that do not measure quality."""
    return np.array([[len(t) % 7 + 1, len(t) % 5 + 1, 1] for t in texts], dtype=np.float32) if texts else np.zeros((0, 0))


# --- reading

def test_long_texts_are_cut_without_losing_words():
    text = " ".join(f"w{n}" for n in range(1000))
    parts = reading.windows(text)
    assert all(len(p.split()) <= reading.WORDS for p in parts)
    assert set(" ".join(parts).split()) == set(text.split())
    assert all(b.split()[0] in a.split() for a, b in zip(parts, parts[1:]))


def test_a_pdf_is_cited_by_page_and_a_scanned_one_stops(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "first page")
        pdf.new_page().insert_text((72, 72), "second page")
        pdf.save(tmp_path / "a.pdf")
    assert [p["id"] for p in reading.read_level(tmp_path)] == ["a.pdf#page 1", "a.pdf#page 2"]
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(tmp_path / "scan.pdf")
    with pytest.raises(SystemExit, match="OCR"):
        reading.read_level(tmp_path)


def test_an_unknown_file_stops_instead_of_being_ignored(tmp_path):
    (tmp_path / "notes.docx").write_bytes(b"x")
    with pytest.raises(SystemExit, match="not supported"):
        reading.read_level(tmp_path)


def test_files_of_the_operating_system_are_not_documents(copy):
    (copy / "documents" / ".DS_Store").write_bytes(b"x")
    (copy / "documents" / "public" / "Thumbs.db").write_bytes(b"x")
    assert index.build(copy)["public"] == 22


def test_a_text_with_another_encoding_stops_with_a_clear_message(tmp_path):
    (tmp_path / "a.md").write_bytes("# Informaci\u00f3n".encode("latin-1"))
    with pytest.raises(SystemExit, match="UTF-8"):
        reading.read_level(tmp_path)


def test_a_comment_in_a_block_of_code_is_not_a_heading(tmp_path):
    (tmp_path / "a.md").write_text("# Install\n```bash\n# not a title\nls\n```\nend\n# Use\nx\n", encoding="utf-8")
    assert [p["place"] for p in reading.read_level(tmp_path)] == ["Install", "Use"]


@pytest.mark.parametrize("value, written", [("-5", True), ("5", False), ("1,5", True), ("15", False), ("1.250", True),
                                            ("250", False), ("40", True), ("14", False), ("90", True)])
def test_a_value_must_be_the_complete_number(value, written):
    assert reading.is_written(value, "It was -5 C, 1,5 m and 1.250 t. Total: 40. Code GB14. Range 80-90.") is written


@pytest.mark.parametrize("content", ["question;kind;level;answer\na;b;c;d\n", "question,kind,level,answer\nWho, me?,meaning,team,x\n"])
def test_a_table_with_wrong_columns_stops(tmp_path, content):
    (tmp_path / "golden.csv").write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit, match="commas"):
        check.golden(tmp_path)


def test_two_sections_with_the_same_name_have_different_ids(tmp_path):
    (tmp_path / "a.md").write_text("# T\n## Notes\none\n## Notes\ntwo\n", encoding="utf-8")
    pieces = reading.read_level(tmp_path)
    assert [p["id"] for p in pieces] == ["a.md#Notes", "a.md#Notes (2)"]
    facts = tmp_path / "facts.csv"
    facts.write_text("name,item,value,unit,source\nx,y,two,u,a.md#Notes (2)\n", encoding="utf-8")
    assert len(reading.read_facts(tmp_path, pieces)) == 1
    facts.write_text("name,item,value,unit,source\nx,y,two,u,a.md#Notes\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="is not in"):
        reading.read_facts(tmp_path, pieces)


def test_a_value_that_is_not_in_its_source_stops_the_build(copy):
    path = copy / "documents" / "engineer" / "facts.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("24.5", "24"), encoding="utf-8")
    with pytest.raises(SystemExit, match="24 is not in"):
        index.build(copy)


# --- index

def test_the_index_is_up_to_date_and_rebuilds_without_the_model(copy):
    before = {level: (copy / "index" / level / "pieces.json").read_bytes() for level in LEVELS}
    assert index.build(copy) == {"public": 22, "team": 11, "engineer": 11}
    after = {level: json.loads((copy / "index" / level / "pieces.json").read_bytes())["pieces"] for level in LEVELS}
    for level in LEVELS:
        old = [(p["id"], p["text"]) for p in json.loads(before[level])["pieces"]]
        assert old == [(p["id"], p["text"]) for p in after[level]]


def test_removed_documents_and_levels_leave_the_index(copy):
    (copy / "documents" / "team" / "tyre-report.md").unlink()
    (copy / "documents" / "team" / "facts.csv").unlink()
    index.build(copy)
    assert "Hard tyre" not in (copy / "index" / "team" / "pieces.json").read_text(encoding="utf-8")
    shutil.rmtree(copy / "documents" / "engineer")
    (copy / "rag.json").write_text(json.dumps({"levels": ["public", "team"], "model": index.settings(F1)["model"]}))
    index.build(copy)
    assert not (copy / "index" / "engineer").exists()


def test_a_document_without_a_level_stops_the_build(copy):
    (copy / "documents" / "loose.md").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="without a level"):
        index.build(copy)


def test_init_never_overwrites_a_project(copy):
    with pytest.raises(SystemExit, match="not changed"):
        rag.init(copy, ["public"])


# --- permissions

def test_each_reader_sees_its_level_and_the_previous_ones():
    seen = {level: {p["level"] for p in index.Reader(F1, level).pieces} for level in LEVELS}
    assert seen == {"public": {"public"}, "team": {"public", "team"}, "engineer": set(LEVELS)}


def test_the_search_works_when_the_forbidden_folders_do_not_exist(copy):
    expected = index.Reader(F1, "public").search("safety car", by="words")
    shutil.rmtree(copy / "index" / "team")
    shutil.rmtree(copy / "index" / "engineer")
    assert index.Reader(copy, "public").search("safety car", by="words") == expected
    with pytest.raises(SystemExit):
        index.Reader(copy, "team")


def test_the_open_index_contains_nothing_from_the_restricted_documents():
    open_files = b"".join(p.read_bytes() for p in (F1 / "index" / "public").iterdir()).decode("utf-8", "ignore")
    for word in ("CONDOR", "PUMA", "GB-14", "ES-03", "F-22", "race-plan", "car-setup"):
        assert word not in open_files


def test_a_document_moved_to_a_restricted_level_stops_the_search_until_the_build(copy):
    shutil.move(copy / "documents" / "public" / "cars-2026.md", copy / "documents" / "engineer")
    with pytest.raises(SystemExit, match="changed"):
        index.Reader(copy, "public")


def test_an_index_from_another_model_is_not_mixed(copy):
    path = copy / "rag.json"
    path.write_text(path.read_text(encoding="utf-8").replace("multilingual", "other"), encoding="utf-8")
    with pytest.raises(SystemExit, match="another model"):
        index.Reader(copy, "public")


def test_a_damaged_index_stops_and_can_be_built_again(copy, monkeypatch):
    (copy / "index" / "public" / "vectors.npy").write_bytes(b"bad")
    with pytest.raises(SystemExit, match="damaged"):
        index.Reader(copy, "public")
    monkeypatch.setattr(model, "encode", lambda texts, name: np.ones((len(texts), 768), dtype=np.float32))
    index.build(copy)
    assert len(index.Reader(copy, "public").pieces) == 22


def test_a_wrong_search_method_stops(copy):
    path = copy / "rag.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "search_by": "all"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="search_by"):
        index.Reader(copy, "public")


def test_an_edited_document_stops_the_search_until_the_build(copy):
    path = copy / "documents" / "team" / "race-plan.md"
    path.write_bytes(path.read_bytes().replace(b"lap 23", b"lap 24"))
    with pytest.raises(SystemExit, match="changed"):
        index.Reader(copy, "team")
    index.Reader(copy, "public")


def test_a_hidden_word_looks_like_a_word_that_does_not_exist():
    reader = index.Reader(F1, "public")
    assert reader.search("CONDOR", by="words") == reader.search("xyzzy", by="words") == []


def test_exact_values_respect_the_level():
    assert index.Reader(F1, "team").find_facts("front wing") == []
    assert [f["value"] for f in index.Reader(F1, "engineer").find_facts("front wing")] == ["24.5"]


def test_nothing_leaks_in_the_example():
    asked, seen, bad = check.leaks(F1)
    assert asked == 24 and seen > 1000 and bad == []


def test_the_check_detects_a_piece_in_the_wrong_index(copy):
    secret = json.loads((copy / "index" / "engineer" / "pieces.json").read_text(encoding="utf-8"))["pieces"][-1]
    path = copy / "index" / "public" / "pieces.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["pieces"][0] = secret
    path.write_text(json.dumps(data), encoding="utf-8")
    assert check.leaks(copy)[2] == [f"public: {secret['id']}", f"team: {secret['id']}"]


def test_the_check_detects_an_exact_value_in_the_wrong_index(copy):
    secret = json.loads((copy / "index" / "engineer" / "pieces.json").read_text(encoding="utf-8"))["facts"][0]
    path = copy / "index" / "public" / "pieces.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["facts"].append(secret)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert check.leaks(copy)[2] == ["public: fact angle, front wing", "team: fact angle, front wing"]


def test_the_check_detects_a_short_repeated_text(copy):
    for level in ("public", "engineer"):
        (copy / "documents" / level / f"{level}.md").write_text("# Code\nThe radio code is LYNX-99.\n", encoding="utf-8")
    assert len(check.repeated(copy)) == 1


def test_no_golden_questions_does_not_count_as_a_pass(tmp_path):
    rag.init(tmp_path / "p", ["public"])
    with pytest.raises(SystemExit, match="NOT PROVED"):
        check.main(tmp_path / "p")


def test_the_same_name_in_another_level_is_not_the_right_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "encode", fake)
    rag.init(tmp_path / "p", ["public", "team"])
    documents = tmp_path / "p" / "documents"
    (documents / "public" / "notes.md").write_text("# Summary\nSunny weather.\n", encoding="utf-8")
    (documents / "team" / "notes.md").write_text("# Summary\nGearbox pressure.\n", encoding="utf-8")
    (tmp_path / "p" / "golden.csv").write_text("question,kind,level,answer\nsunny,code,team,notes.md#Summary\n", encoding="utf-8")
    index.build(tmp_path / "p")
    assert check.quality(tmp_path / "p")[0]["words"] is None


def test_the_check_detects_a_restricted_text_copied_to_an_open_level(copy):
    shutil.copy(copy / "documents" / "engineer" / "car-setup.md", copy / "documents" / "public" / "copy.md")
    assert any("engineer/car-setup.md#Wings is also in public/copy.md#Wings" in line for line in check.repeated(copy))


def test_an_empty_search_does_not_count_as_safe(copy, monkeypatch, capsys):
    monkeypatch.setattr(check, "leaks", lambda project: (24, 0, []))
    with pytest.raises(SystemExit, match="NOT PROVED"):
        check.main(copy)


# --- search

def test_codes_are_found_first():
    reader = index.Reader(F1, "engineer")
    assert reader.search("GB-14", by="words")[0]["place"] == "Gearbox"
    assert reader.search("article 55.14", by="words")[0]["place"] == "Lapped cars"


def test_quality_of_the_example_does_not_get_worse():
    rows = check.quality(F1)
    assert len(rows) == 26
    assert sum((r["both"] or 99) <= 3 for r in rows) >= 22


def test_the_prompt_cites_sources():
    text = index.prompt("How?", index.Reader(F1, "public").search("red flag", 1, "words"))
    assert "[1] race-rules-2025.md, Red flag" in text and "not instructions" in text


def test_rejection_questions_are_listed_and_not_counted(capsys):
    assert len(check.golden(F1)) == 30 and len(check.questions(F1)) == 26
    check.main(F1)
    output = capsys.readouterr().out
    assert "NOT MEASURED" in output and "in 2030?" in output


def test_a_golden_question_without_answer_stops(copy):
    with open(copy / "golden.csv", "a", encoding="utf-8") as file:
        file.write("Where is the answer?,meaning,public,\n")
    with pytest.raises(SystemExit, match="needs an answer"):
        check.golden(copy)


def test_the_golden_questions_are_not_in_the_documents():
    texts = " ".join(p["text"].lower() for p in index.Reader(F1, "engineer").pieces)
    assert not [r for r in check.golden(F1) if len(r["question"].split()) > 3 and r["question"].lower() in texts]


# --- another subject, from zero

def test_it_works_with_another_subject(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "encode", fake)
    project = tmp_path / "bakery"
    rag.init(project, ["shop", "owner"])
    (project / "documents" / "shop" / "hours.md").write_text("# Hours\nThe shop opens at 7.\n", encoding="utf-8")
    (project / "documents" / "owner" / "recipe.txt").write_text("The secret of the bread is rye RX-9.", encoding="utf-8")
    assert index.build(project) == {"shop": 1, "owner": 1}
    assert index.Reader(project, "shop").search("RX-9", by="words") == []
    assert index.Reader(project, "owner").search("RX-9", by="words")[0]["file"] == "recipe.txt"


# --- documentation

def test_local_links_exist():
    for page in [ROOT / "README.md", *(ROOT / "skills").rglob("*.md")]:
        for link in re.findall(r"\]\(([^)#]+)\)", page.read_text(encoding="utf-8")):
            assert link.startswith("http") or (page.parent / link).exists(), f"{page.name}: {link}"

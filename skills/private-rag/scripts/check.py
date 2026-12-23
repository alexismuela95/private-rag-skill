"""Measure the search with golden questions and look for information at the wrong level."""
import re
from pathlib import Path

import numpy as np

import model
from index import METHODS, Reader, allowed, settings
from reading import fingerprint, read_facts, read_level, read_table

FACT = ("name", "item", "value", "unit", "source")
CUTS = (r"(?<=[.!?;])[\"'”’»)]*\s+", r"(?<=[.!?;:])[\"'”’»)]*\s+")  # with and without cutting at the colon
SENTENCE = 5  # shorter sentences are compared only as complete sections


def golden(project: Path) -> list[dict]:
    """Questions with a known answer, written before the first measurement."""
    path = project / "golden.csv"
    if not path.exists():
        raise SystemExit(f"{path} does not exist. Write the golden questions before looking at any result.")
    rows = read_table(path, "question,kind,level,answer")
    asked = [(row["level"], " ".join(row["question"].lower().split())) for row in rows]
    for row, key in zip(rows, asked):
        if not key[1]:
            raise SystemExit("golden.csv: there is a row without a question")
        if asked.count(key) > 1:
            raise SystemExit(f"golden.csv: '{row['question']}' is repeated")
        if (row["kind"] == "rejection") == bool(row["answer"]):
            raise SystemExit(f"golden.csv: '{row['question']}' needs an answer, or the kind 'rejection' without answer")
    return rows


def questions(project: Path) -> list[dict]:
    rows = [r for r in golden(project) if r["kind"] != "rejection"]
    if not rows:
        raise SystemExit("NOT PROVED: golden.csv has no questions with an answer.")
    return rows


def question_vectors(project: Path, rows: list[dict]) -> list[np.ndarray]:
    """Vectors of the questions, saved so the check can be repeated without the model."""
    config, path = settings(project), project / "golden.npz"
    known = {}
    if path.exists():
        with np.load(path) as file:
            if str(file["model"]) == config["model"]:
                known = dict(zip(file["sha256"].tolist(), file["vectors"].astype(np.float32)))
    keys = [fingerprint(r["question"]) for r in rows]
    new = {k: r["question"] for k, r in zip(keys, rows) if k not in known}
    if new or set(known) != set(keys):
        known.update(zip(new, model.encode(list(new.values()), config["model"])))
        known = {k: known[k] for k in keys}
        np.savez_compressed(path, model=config["model"], sha256=np.array(list(known)),
                            vectors=np.array(list(known.values())).astype(np.float16))
    return [known[k] for k in keys]


def quality(project: Path) -> list[dict]:
    """Position of the right piece for each method, asked by a reader who may see it."""
    rows, readers = questions(project), {}
    for row, vector in zip(rows, question_vectors(project, rows)):
        if row["level"] not in readers:
            readers[row["level"]] = Reader(project, row["level"])
        reader = readers[row["level"]]
        if row["answer"] not in {p["id"] for p in reader.pieces if p["level"] == row["level"]}:
            raise SystemExit(f"golden.csv: '{row['answer']}' does not exist in the level '{row['level']}'")
        for method in METHODS:
            found = [(p["level"], p["id"]) for p in reader.search(row["question"], 10, method, vector)]
            right = row["level"], row["answer"]  # two levels can have the same file name
            row[method] = found.index(right) + 1 if right in found else None
    return rows


def leaks(project: Path) -> tuple[int, int, list[str]]:
    """Compare all the content that each reader can open with the documents of its levels.

    The truth is the folder of the document, not the index. The forbidden questions are asked too, to test the search.
    """
    levels, rows = settings(project)["levels"], questions(project)
    home, facts = {}, {}
    for level in levels:
        folder = project / "documents" / level
        pieces = read_level(folder)
        home[level] = {fingerprint(p["id"] + p["text"]) for p in pieces}
        facts[level] = {tuple(f[c] for c in FACT) for f in read_facts(folder, pieces)}
    asked, seen, bad = 0, 0, []
    vectors = question_vectors(project, rows)
    for name in levels[:-1]:
        reader, open_levels = Reader(project, name), allowed(levels, name)
        permitted = set().union(*(home[level] for level in open_levels))
        exact = set().union(*(facts[level] for level in open_levels))
        bad += [f"{name}: {p['id']}" for p in reader.pieces if fingerprint(p["id"] + p["text"]) not in permitted]
        bad += [f"{name}: fact {f['name']}, {f['item']}" for f in reader.facts if tuple(f[c] for c in FACT) not in exact]
        for row, vector in zip(rows, vectors):
            if row["level"] not in open_levels:
                asked += 1
                found = [p for method in METHODS for p in reader.search(row["question"], 50, method, vector)]
                seen += len(found)
                bad += [f"{name}: {p['id']}" for p in found if fingerprint(p["id"] + p["text"]) not in permitted]
    return asked, seen, sorted(set(bad))


def not_proved(project: Path) -> list[str]:
    """Levels where the absence of leaks means nothing, because there was nothing to ask or to find."""
    levels, asked = settings(project)["levels"], {row["level"] for row in questions(project)}
    used = {piece["level"] for piece in Reader(project, levels[-1]).pieces}
    empty = [f"a reader of '{level}' has no documents" for level in levels[:-1] if not Reader(project, level).pieces]
    return empty + [f"golden.csv has no questions about '{level}'" for level in levels[1:] if level in used and level not in asked]


def words(text: str) -> str:
    """Only the words, so that punctuation and line breaks do not hide a copy."""
    return " " + " ".join(re.findall(r"\w+", text.lower())) + " "


def repeated(project: Path) -> list[str]:
    """A restricted section, or one of its sentences, that is also written at a more open level."""
    before, sections, starts, found = [], {}, set(), []
    for level in settings(project)["levels"]:
        pieces = [(f"{level}/{p['id']}", p["text"], words(p["text"])) for p in read_level(project / "documents" / level)]
        for name, text, whole in pieces:
            sentences = [words(x) for cut in CUTS for x in re.split(cut, text)]
            # most sentences are discarded by their first words, without reading the other documents
            sentences = [x for x in sentences if len(x.split()) >= SENTENCE and tuple(x.split()[:SENTENCE]) in starts]
            place = sections.get(whole) or next((where for where, other in before if any(x in other for x in sentences)), None)
            if place and whole.strip():
                found.append(f"{name} is also in {place}")
        for name, _, whole in pieces:
            before.append((name, whole))
            sections.setdefault(whole, name)
            each = whole.split()
            starts.update(zip(*(each[n:] for n in range(SENTENCE))))
    return found


def main(project: Path) -> None:
    rows = quality(project)
    print("Right piece in first place (in the first three)\n")
    print(f"{'':12}{'questions':>10}" + "".join(f"{m:>12}" for m in METHODS))
    for kind in [*dict.fromkeys(r["kind"] for r in rows), "all"]:
        group = [r for r in rows if kind in (r["kind"], "all")]
        cells = [f"{sum(r[m] == 1 for r in group)} ({sum((r[m] or 99) <= 3 for r in group)})" for m in METHODS]
        print(f"{kind:12}{len(group):>10}" + "".join(f"{c:>12}" for c in cells))
    rejections = [r["question"] for r in golden(project) if r["kind"] == "rejection"]
    if rejections:
        print("\nNOT MEASURED  The documents do not answer these questions. Ask them to the assistant: it must say so.")
        for question in rejections:
            print(f"  - {question}")
    copies = repeated(project)
    for line in copies:
        print(f"\nREPEATED  {line}")
    if len(settings(project)["levels"]) == 1:
        print("\nThis project has one level, so there are no permissions to check.")
        return
    asked, seen, bad = leaks(project)
    print(f"\nForbidden questions: {asked}. Pieces returned: {seen}. Content from a forbidden level: {len(bad)}.")
    for line in bad:
        print(f"LEAK  {line}")
    if bad or copies:
        raise SystemExit(1)
    missing = not_proved(project) or ([] if asked and seen else ["no forbidden question returned results"])
    if missing:
        raise SystemExit("\nNOT PROVED: " + "; ".join(missing) + ". The absence of leaks means nothing there.")

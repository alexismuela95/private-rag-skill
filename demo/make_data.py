"""Write demo/data.js: the pieces of the example and how similar each one is to each golden question.

Usage: python demo/make_data.py      (needs the language model, only for the questions without an answer)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills" / "private-rag" / "scripts"))
import model  # noqa: E402
import index  # noqa: E402
from check import golden, question_vectors, questions  # noqa: E402
from index import STOPWORDS, Reader, settings  # noqa: E402

PROJECT = ROOT / "examples" / "f1"


def main():
    config, rows = settings(PROJECT), golden(PROJECT)
    reader = Reader(PROJECT, config["levels"][-1])
    answered = questions(PROJECT)
    vectors = {row["question"]: vector for row, vector in zip(answered, question_vectors(PROJECT, answered))}
    rest = [row["question"] for row in rows if row["question"] not in vectors]
    vectors.update(zip(rest, model.encode(rest, config["model"])))
    data = {
        "levels": config["levels"], "stopwords": sorted(STOPWORDS),
        "pieces": [{key: piece[key] for key in ("level", "id", "file", "place", "text")} for piece in reader.pieces],
        "facts": [{**{key: fact[key] for key in ("level", "source")}, "text": index.value_line(fact)} for fact in reader.facts],
        "questions": [{**row, "similar": [round(float(v), 6) for v in reader.matrix @ np.asarray(vectors[row["question"]], np.float32)]} for row in rows]}
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    (ROOT / "demo" / "data.js").write_text(f"const DATA = {text};\nif (typeof module !== \"undefined\") module.exports = DATA;\n", encoding="utf-8", newline="\n")
    print(len(data["pieces"]), "pieces,", len(rows), "questions")


if __name__ == "__main__":
    main()

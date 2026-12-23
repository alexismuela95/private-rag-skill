"""The demo page must give the same results as the real search, with the same documents."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from check import question_vectors, questions
from index import METHODS, Reader

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "examples" / "f1"
SCRIPT = """
const data = require(process.argv[1]), { search } = require(process.argv[2])(data), out = {};
for (const q of data.questions) for (const reader of data.levels) for (const by of ["words", "meaning", "both"])
  out[[q.question, reader, by].join("|")] = search(reader, q.question, by, q.similar).slice(0, 10).map(p => [p.level, p.id, p.text]);
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_the_demo_gives_the_same_results():
    command = ["node", "-e", SCRIPT, str(ROOT / "demo" / "data.js"), str(ROOT / "demo" / "search.js")]
    page = json.loads(subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=True).stdout)
    rows = questions(PROJECT)
    vectors = question_vectors(PROJECT, rows)
    for level in ("public", "team", "engineer"):
        reader = Reader(PROJECT, level)
        for row, vector in zip(rows, vectors):
            for by in METHODS:
                found = [[p["level"], p["id"], p["text"]] for p in reader.search(row["question"], 10, by, vector)]
                assert page[f"{row['question']}|{level}|{by}"] == found, (row["question"], level, by)

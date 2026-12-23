"""Measurements behind the technical decisions: the heading of a chunk, and similar numbers.

Usage: python experiments/embedding_checks.py      (needs the language model)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills" / "private-rag" / "scripts"))
import index  # noqa: E402
import model  # noqa: E402

QUESTION = "How much does the hard tyre wear?"
CHUNK = "It loses 0.05 seconds per lap and needs two laps to reach its temperature."


def similarity(one: str, two: str) -> float:
    first, second = model.encode([one, two], index.settings(ROOT / "examples" / "f1")["model"])
    return float(first @ second)


if __name__ == "__main__":
    print(f"Question and chunk without its heading: {similarity(QUESTION, CHUNK):.2f}")
    print(f"Question and chunk with its heading:    {similarity(QUESTION, 'Hard tyre' + chr(10) + CHUNK):.2f}")
    print(f"The bridge is safe, or is not safe:     {similarity('The bridge is safe.', 'The bridge is not safe.'):.2f}")
    print(f"24.5 degrees and 25.4 degrees:          {similarity('Front wing at 24.5 degrees', 'Front wing at 25.4 degrees'):.2f}")

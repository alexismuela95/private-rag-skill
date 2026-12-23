"""Private RAG: search your own documents, with levels of access and citations.

  python rag.py init   PROJECT --levels public team engineer
  python rag.py build  PROJECT
  python rag.py search PROJECT "question" --as team
  python rag.py facts  PROJECT "front wing" --as engineer
  python rag.py check  PROJECT
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check  # noqa: E402
import index  # noqa: E402

MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"


def init(project: Path, levels: list[str]) -> None:
    if (project / "rag.json").exists():
        raise SystemExit(f"{project} already has a rag.json. It was not changed.")
    if not index.valid_levels(levels):
        raise SystemExit("Each level needs a different name, with lowercase letters, numbers or _")
    for level in levels:
        (project / "documents" / level).mkdir(parents=True, exist_ok=True)
    config = {"levels": levels, "model": MODEL, "search_by": "both"}
    (project / "rag.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (project / "golden.csv").write_text("question,kind,level,answer\n", encoding="utf-8")
    (project / ".gitignore").write_text("# private by default\ndocuments/\nindex/\ngolden.*\n", encoding="utf-8")
    print(f"Created {project}. Put each document in the folder of its level: {', '.join(levels)}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["init", "build", "search", "facts", "check"])
    parser.add_argument("project", type=Path)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--levels", nargs="+", default=["public", "private"], help="from open to restricted")
    parser.add_argument("--as", dest="reader", help="level of the reader (default: the most open)")
    parser.add_argument("--by", choices=index.METHODS, help="way of searching")
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--prompt", action="store_true", help="print the text for a language model")
    args = parser.parse_args()
    if args.action == "init":
        return init(args.project, args.levels)
    if args.action == "build":
        for level, count in index.build(args.project).items():
            print(f"{level}: {count} pieces")
        return None
    if args.action == "check":
        return check.main(args.project)
    if not args.question:
        parser.error("write the question between quotes")
    if args.top < 1:
        parser.error("--top must be 1 or more")
    reader = index.Reader(args.project, args.reader or index.settings(args.project)["levels"][0])
    if args.action == "facts":
        found = False
        for f in reader.find_facts(args.question):
            print(f"{index.value_line(f)}   <- {f['level']}/{f['source']}")
            found = True
        if not found:
            print("No results for this reader.")
        return None
    found = reader.search(args.question, args.top, args.by)
    if args.prompt:
        print(index.prompt(args.question, found, reader.facts))
        return None
    if not found:
        print("No results for this reader.")
    for n, p in enumerate(found, 1):
        print(f"[{n}] {p['level']}/{p['id']}\n    {p['text']}")
        for f in reader.facts_of([p]):
            print(f"    = {index.value_line(f)}")
    return None


if __name__ == "__main__":
    main()

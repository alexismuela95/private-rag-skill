"""Read the documents of one level and cut them into pieces that can be cited."""
import csv
import hashlib
import io
import re
from pathlib import Path

WORDS, OVERLAP = 220, 40  # the model reads up to 512 tokens
TYPES = {".md", ".txt", ".pdf"}
GROUP = "'’\u00a0\u202f\u2009"  # separate thousands, as in 1'250
SYSTEM_FILES = {".DS_Store", "Thumbs.db", "desktop.ini"}  # created by macOS and Windows


def fingerprint(content: bytes | str) -> str:
    return hashlib.sha256(content.encode("utf-8") if isinstance(content, str) else content).hexdigest()


def files(folder: Path) -> dict[str, Path]:
    """Every file of a level, by its relative name."""
    found = sorted(p for p in folder.rglob("*") if p.is_file() and p.name not in SYSTEM_FILES)
    return {p.relative_to(folder).as_posix(): p for p in found}


def fingerprints(folder: Path) -> dict[str, str]:
    """Saved with the index, to know if the documents changed after the build."""
    return {name: fingerprint(path.read_bytes()) for name, path in files(folder).items()}


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise SystemExit(f"{path}: the text is not UTF-8. Save it again with the UTF-8 encoding.") from None


def read_table(path: Path, columns: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(read_text(path), newline=""))
    if set(reader.fieldnames or []) != set(columns.split(",")):
        raise SystemExit(f"{path}: the first line must be {columns} (separated by commas, not by semicolons)")
    rows = list(reader)
    for n, row in enumerate(rows, 2):
        if None in row or None in row.values():
            raise SystemExit(f"{path}: row {n} does not have {len(reader.fieldnames)} columns. Put quotes around a text with commas.")
    return rows


def split_headings(text: str) -> list[tuple[str, str]]:
    """Markdown headings. A line with # inside a block of code is not a heading."""
    found, fence = [("start", [])], None
    for line in text.splitlines():
        mark = re.match(r" {0,3}(`{3,}|~{3,})(.*)$", line)
        if mark and fence is None and not (mark[1][0] == "`" and "`" in mark[2]):
            fence = mark[1]
        elif mark and fence and mark[1].startswith(fence) and not mark[2].strip():
            fence = None
        title = None if fence else re.match(r"#{1,6}[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$", line)
        if title:
            found.append((title[1], []))
        else:
            found[-1][1].append(line)
    return [(place, "\n".join(lines)) for place, lines in found]


def windows(text: str, size: int = WORDS, overlap: int = OVERLAP) -> list[str]:
    """Cut a long text. Neighbours share some words, so an idea at the cut is not lost."""
    words = re.findall(r"[^ \t\r\n\f\v]+", text)  # a fixed space, as in 1\u00a0250, does not cut a number
    if len(words) <= size:
        return [" ".join(words)] if words else []
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - overlap, step)]


def sections(path: Path) -> list[tuple[str, str]]:
    """(place, text) pairs. The place is what a person needs to find the text: a heading or a page."""
    if path.suffix.lower() == ".pdf":
        import pymupdf
        with pymupdf.open(path) as pdf:
            found = [(f"page {n}", page.get_text()) for n, page in enumerate(pdf, 1)]
    else:
        found = split_headings(read_text(path))
    named, used = [], set()
    for place, text in found:
        place, n = place.strip(), 1
        name = place
        while name in used:  # a second "Notes" becomes "Notes (2)", so a citation has only one meaning
            n += 1
            name = f"{place} ({n})"
        used.add(name)
        named.append((name, text))
    return [(place, text) for place, text in named if text.strip()]


def read_level(folder: Path) -> list[dict]:
    pieces, used = [], set()
    for name, path in files(folder).items():
        if name == "facts.csv":
            continue
        if path.suffix.lower() not in TYPES:
            raise SystemExit(f"{path}: this type of file is not supported. Convert it to .md, .txt or .pdf, or remove it.")
        found = sections(path)
        if not found:
            raise SystemExit(f"{path}: no text found. A scanned PDF needs OCR. Remove an empty file.")
        source = fingerprint(path.read_bytes())
        for place, text in found:
            for n, body in enumerate(windows(text), 1):
                piece_id = f"{name}#{place}" + (f"/{n}" if n > 1 else "")
                while piece_id in used:  # a heading can look like the second part of another one
                    piece_id += "'"
                used.add(piece_id)
                pieces.append({"id": piece_id, "file": name, "place": place, "text": body, "sha256": source})
    return pieces


def is_written(value: str, text: str) -> bool:
    """The complete number, with or without its unit: 10 is in 10mm, but 5 is not in -5, 1,5 or 1.15, and 14 is not in GB-14."""
    number = r"[ \u00a0\u202f\u2009]".join(map(re.escape, re.split(r"[ \u00a0\u202f\u2009]", value)))
    before = rf"(?<!\w)(?<!\d[.,{GROUP}])(?<!(?<!\w)[-−])(?<!\d[eE][+−])"
    after = rf"(?!\d|[.,{GROUP}]\d|[eE][-+]?\d)" if value[-1].isdigit() else r"(?!\w)"
    for found in re.finditer(before + number + after, text):
        code = re.search(r"[\w-]*-$", text[max(0, found.start() - 60):found.start()])
        if not code or not re.search(r"[^\W\d_]", code[0]):
            return True
    return False


def read_facts(folder: Path, pieces: list[dict]) -> list[dict]:
    """Exact values with their unit. Each value must be written in the section that it cites."""
    path = folder / "facts.csv"
    if not path.exists():
        return []
    texts = {}
    for piece in pieces:
        key = f"{piece['file']}#{piece['place']}"
        texts[key] = texts.get(key, "") + " " + piece["text"]
    for piece in pieces:  # a part of a long section can be cited too
        if piece["id"] != f"{piece['file']}#{piece['place']}":
            texts[piece["id"]] = piece["text"]
    rows = read_table(path, "name,item,value,unit,source")
    for row in rows:
        if not row["value"] or not is_written(row["value"], texts.get(row["source"], "")):
            raise SystemExit(f"{path}: the value {row['value']} is not in {row['source']}. Write it exactly as in the source.")
    return rows

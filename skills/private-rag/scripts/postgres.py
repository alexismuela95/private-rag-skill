"""Load a project into PostgreSQL, where each level is a role and the database hides the forbidden rows.

  python postgres.py load   PROJECT --schema rag_f1       (as the administrator of the database)
  python postgres.py search "question" --schema rag_f1      (as any reader)
  python postgres.py facts  "front wing" --schema rag_f1    (as any reader)

The connection uses the standard variables of PostgreSQL: PGHOST, PGPORT, PGDATABASE, PGUSER and PGPASSWORD.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import psycopg2  # noqa: E402

import model  # noqa: E402
from index import heading, matching, read_index, settings, tokens, value_line, written_in  # noqa: E402

SCHEMA = Path(__file__).resolve().parents[1] / "assets" / "schema.sql"


def literal(vector) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vector) + "]"


def create(cursor, schema: str, levels: list[str], size: int, name: str) -> None:
    cursor.execute(SCHEMA.read_text(encoding="utf-8").replace("{schema}", schema).replace("{size}", str(size)))
    cursor.execute(f"INSERT INTO {schema}.setting VALUES (%s)", (name,))
    previous = None
    for n, level in enumerate(levels):
        role = f"{schema}_{level}"
        cursor.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,))
        if cursor.fetchone():
            raise SystemExit(f"The role {role} already exists. Choose another --schema.")
        cursor.execute(f"CREATE ROLE {role} NOLOGIN")
        cursor.execute(f"GRANT {previous} TO {role}" if previous else
                       f"GRANT USAGE ON SCHEMA {schema} TO {role};"
                       f"GRANT SELECT ON {schema}.piece, {schema}.fact, {schema}.setting TO {role};"
                       f"GRANT EXECUTE ON FUNCTION {schema}.search TO {role}")
        cursor.execute(f"INSERT INTO {schema}.level VALUES (%s, %s)", (level, n))
        previous = role


def model_name(connection, schema: str) -> str:
    with connection.cursor() as cursor:
        cursor.execute(f"SELECT model FROM {schema}.setting")
        return cursor.fetchone()[0]


def load(connection, project: Path, schema: str) -> int:
    """Everything in one transaction: if something fails, the previous content stays."""
    config = settings(project)
    levels, name = config["levels"], config["model"]
    content = {level: read_index(project, level) for level in levels}
    size = next((vectors.shape[1] for pieces, vectors, _ in content.values() if pieces), None)
    if size is None:
        raise SystemExit(f"{project} has no pieces. Nothing was changed.")
    total = 0
    with connection, connection.cursor() as cursor:
        cursor.execute("SELECT obj_description(oid, 'pg_namespace') FROM pg_namespace WHERE nspname = %s", (schema,))
        found = cursor.fetchone()
        if found and found[0] != "private-rag":
            raise SystemExit(f"The schema {schema} belongs to something else. Nothing was changed.")
        if not found:
            create(cursor, schema, levels, size, name)
        cursor.execute(f"SELECT name FROM {schema}.level ORDER BY position")
        if [row[0] for row in cursor.fetchall()] != levels:
            raise SystemExit("The levels of the project changed. Load it into a new --schema.")
        if model_name(connection, schema) != name:
            raise SystemExit(f"{schema} was loaded with another model. Load the project into a new --schema.")
        cursor.execute(f"DELETE FROM {schema}.piece; DELETE FROM {schema}.fact")
        for level, (pieces, vectors, facts) in content.items():
            for p, v in zip(pieces, vectors):
                cursor.execute(f"INSERT INTO {schema}.piece (id, level, file, place, body, sha256, vector, terms) "
                               "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                               (p["id"], level, p["file"], p["place"], p["text"], p["sha256"], literal(v), " ".join(tokens(heading(p)))))
            for f in facts:
                cursor.execute(f"INSERT INTO {schema}.fact VALUES (%s, %s, %s, %s, %s, %s)",
                               (level, f["name"], f["item"], f["value"], f["unit"], f["source"]))
            total += len(pieces)
    return total


def search(connection, schema: str, question: str, vector, how_many: int = 3) -> list[tuple]:
    with connection.cursor() as cursor:
        cursor.execute(f"SELECT level, id, body FROM {schema}.search(%s, %s, %s)", (" ".join(tokens(question)), literal(vector), how_many))
        return cursor.fetchall()


def read_facts(connection, schema: str) -> list[dict]:
    """The exact values that the database lets this user see."""
    columns = ("level", "name", "item", "value", "unit", "source")
    with connection.cursor() as cursor:
        cursor.execute(f"SELECT {', '.join(columns)} FROM {schema}.fact ORDER BY level, source, name, item")
        return [dict(zip(columns, row)) for row in cursor.fetchall()]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["load", "search", "facts"])
    parser.add_argument("text", metavar="PROJECT or question", help="the project to load, the question to search, or a few words of a value")
    parser.add_argument("--schema", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,20}", args.schema):
        parser.error("the schema needs lowercase letters, numbers or _ (21 characters at most)")
    connection = psycopg2.connect("")
    if args.action == "load":
        print(f"{load(connection, Path(args.text), args.schema)} pieces in {args.schema}")
        return
    facts = read_facts(connection, args.schema)
    if args.action == "facts":
        lines = [f"{value_line(f)}   <- {f['level']}/{f['source']}" for f in matching(facts, args.text)]
        print("\n".join(lines) or "No results for this reader.")
        return
    vector = model.encode([args.text], model_name(connection, args.schema))[0]
    for n, (level, piece, body) in enumerate(search(connection, args.schema, args.text, vector), 1):
        print(f"[{n}] {level}/{piece}\n    {body}")
        for f in written_in(facts, [{"level": level, "id": piece}]):
            print(f"    = {value_line(f)}")


if __name__ == "__main__":
    main()

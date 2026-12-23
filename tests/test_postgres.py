"""Try to read or change forbidden rows. Needs an empty test database, given by PGDATABASE and RAG_TEST_POSTGRES=1."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

if os.getenv("RAG_TEST_POSTGRES") != "1":
    pytest.skip("set RAG_TEST_POSTGRES=1 to use a test database", allow_module_level=True)

import psycopg2
from psycopg2.errors import InsufficientPrivilege

import check
import postgres

F1 = Path(__file__).resolve().parents[1] / "examples" / "f1"
LEVELS = ["public", "team", "engineer"]
S = "rag_test"
PASSWORD = "only-for-this-test"


@pytest.fixture(scope="module")
def users():
    admin = psycopg2.connect("")
    admin.autocommit = True
    with admin.cursor() as cursor:
        def clean():
            cursor.execute(f"DROP SCHEMA IF EXISTS {S} CASCADE")
            for role in [f"{S}_user_{x}" for x in [*LEVELS, "none"]] + [f"{S}_{x}" for x in reversed(LEVELS)]:
                cursor.execute(f"DROP ROLE IF EXISTS {role}")
        clean()
        other = psycopg2.connect("")
        assert postgres.load(other, F1, S) == 44
        assert postgres.load(other, F1, S) == 44  # loading twice does not duplicate
        for level in LEVELS:
            cursor.execute(f"CREATE ROLE {S}_user_{level} LOGIN PASSWORD '{PASSWORD}' IN ROLE {S}_{level}")
        cursor.execute(f"CREATE ROLE {S}_user_none LOGIN PASSWORD '{PASSWORD}'")
        cursor.execute(f"GRANT USAGE ON SCHEMA {S} TO {S}_user_none; GRANT SELECT ON {S}.piece TO {S}_user_none")
        connections = {x: psycopg2.connect("", user=f"{S}_user_{x}", password=PASSWORD) for x in [*LEVELS, "none"]}
        for c in connections.values():
            c.autocommit = True
        yield connections
        for c in [other, *connections.values()]:
            c.close()
        cursor.execute(f"DROP OWNED BY {S}_user_none")
        clean()


def ask(connection, query, *values):
    with connection.cursor() as cursor:
        cursor.execute(query, values)
        return cursor.fetchall()


@pytest.mark.parametrize("table", ["piece", "fact"])
def test_each_user_sees_exactly_its_levels(users, table):
    seen = {x: {r[0] for r in ask(users[x], f"SELECT DISTINCT level FROM {S}.{table}")} for x in LEVELS}
    assert seen == {"public": {"public"}, "team": {"public", "team"}, "engineer": set(LEVELS)}


def test_a_user_without_a_level_sees_nothing(users):
    assert ask(users["none"], f"SELECT * FROM {S}.piece") == []


def test_forbidden_questions_return_only_permitted_rows(users):
    rows = check.questions(F1)
    seen = 0
    for name in LEVELS[:-1]:
        for row, vector in zip(rows, check.question_vectors(F1, rows)):
            found = postgres.search(users[name], S, row["question"], vector, 50)
            seen += len(found)
            assert {f[0] for f in found} <= set(LEVELS[:LEVELS.index(name) + 1])
    assert seen > 1000


def test_the_exact_values_follow_the_permissions(users):
    wing = {x: postgres.matching(postgres.read_facts(users[x], S), "front wing") for x in LEVELS}
    assert wing["public"] == wing["team"] == []
    assert [(f["value"], f["unit"]) for f in wing["engineer"]] == [("24.5", "degrees")]


def test_the_right_piece_is_found(users):
    rows = check.questions(F1)
    hits = sum(r["answer"] in [f[1] for f in postgres.search(users[r["level"]], S, r["question"], v)]
               for r, v in zip(rows, check.question_vectors(F1, rows)))
    assert hits >= 20


@pytest.mark.parametrize("trick", [
    f"SET ROLE {S}_engineer",
    f"SET SESSION AUTHORIZATION {S}_user_engineer",
    f"ALTER TABLE {S}.piece DISABLE ROW LEVEL SECURITY",
    f"CREATE OR REPLACE FUNCTION {S}.can_see(l text) RETURNS boolean LANGUAGE sql AS 'SELECT true'",
    f"UPDATE {S}.piece SET level = 'public'",
    f"DELETE FROM {S}.piece",
    f"SET row_security = off; SELECT * FROM {S}.piece",
])
def test_a_user_cannot_raise_its_own_level(users, trick):
    with pytest.raises(InsufficientPrivilege):
        ask(users["public"], trick)
    ask(users["public"], "RESET row_security; SELECT 1")


def test_statistics_do_not_reveal_text(users):
    assert ask(users["public"], "SELECT count(*) FROM pg_stats WHERE schemaname = %s", S) == [(0,)]


def test_a_schema_of_another_program_is_not_touched(users):
    with psycopg2.connect("") as admin, admin.cursor() as cursor:
        cursor.execute("CREATE SCHEMA rag_other")
        admin.commit()
        with pytest.raises(SystemExit, match="Nothing was changed"):
            postgres.load(psycopg2.connect(""), F1, "rag_other")
        cursor.execute("DROP SCHEMA rag_other")


def changed(tmp_path, model, size):
    """The example, with an index made by another model."""
    copy = Path(shutil.copytree(F1, tmp_path / "f1"))
    config = json.loads((copy / "rag.json").read_text(encoding="utf-8"))
    (copy / "rag.json").write_text(json.dumps({**config, "model": model}), encoding="utf-8")
    for level in LEVELS:
        path = copy / "index" / level / "pieces.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps({**data, "model": model}), encoding="utf-8")
        np.save(path.with_name("vectors.npy"), np.ones((len(data["pieces"]), size), dtype=np.float16))
    return copy


@pytest.mark.parametrize("size", [768, 384])
def test_an_index_of_another_model_is_not_loaded_over_the_previous_one(users, tmp_path, size):
    with pytest.raises(SystemExit, match="another model"):
        postgres.load(psycopg2.connect(""), changed(tmp_path, "other/model", size), S)
    assert ask(users["public"], f"SELECT count(*) FROM {S}.piece") == [(22,)]


def test_the_search_uses_the_model_of_the_database(users):
    expected = json.loads((F1 / "rag.json").read_text(encoding="utf-8"))["model"]
    assert postgres.model_name(users["public"], S) == expected
    with pytest.raises(InsufficientPrivilege):
        ask(users["public"], f"UPDATE {S}.setting SET model = 'x'")


def test_a_project_without_pieces_is_not_loaded(users, tmp_path):
    copy = changed(tmp_path, json.loads((F1 / "rag.json").read_text(encoding="utf-8"))["model"], 768)
    for level in LEVELS:
        path = copy / "index" / level / "pieces.json"
        path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "pieces": []}), encoding="utf-8")
        np.save(path.with_name("vectors.npy"), np.zeros((0, 768), dtype=np.float16))
    with pytest.raises(SystemExit, match="no pieces"):
        postgres.load(psycopg2.connect(""), copy, S)

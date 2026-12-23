"""An approximate vector index can hide results from a reader with few permissions.

HNSW selects the nearest vectors first, and PostgreSQL applies the permissions afterwards. If the nearest
vectors are forbidden, the reader receives fewer results than requested, without any warning.

Usage: python experiments/filtered_index.py      (as administrator; temporary objects, nothing is kept)
"""
import psycopg2

ROWS, SIZE, ASK, QUERIES = 20_000, 32, 10, 40
MODES = {
    "Exact search, no index": "SET LOCAL enable_indexscan = off",
    "HNSW index": "SET LOCAL enable_seqscan = off",
    "HNSW index with iterative scan": "SET LOCAL enable_seqscan = off; SET LOCAL hnsw.iterative_scan = strict_order",
}


def main() -> list[tuple[str, float]]:
    connection, result = psycopg2.connect(""), []
    with connection.cursor() as cursor:
        cursor.execute("CREATE EXTENSION IF NOT EXISTS vector; CREATE ROLE rag_experiment_reader; SELECT setseed(0.5)")
        cursor.execute(f"""CREATE TEMP TABLE item AS
            SELECT n AS id, n % 100 = 0 AS open,
                   (SELECT array_agg(random() - 0.5) FROM generate_series(1, {SIZE} + n * 0))::vector({SIZE}) AS v
            FROM generate_series(1, {ROWS}) n""")
        cursor.execute("""CREATE INDEX ON item USING hnsw (v vector_cosine_ops);
            ALTER TABLE item ENABLE ROW LEVEL SECURITY;
            CREATE POLICY read ON item FOR SELECT USING (open);
            GRANT SELECT ON item TO rag_experiment_reader; ANALYZE item""")
        cursor.execute(f"SELECT v::text FROM item WHERE id <= {QUERIES}")
        queries = [row[0] for row in cursor.fetchall()]
        cursor.execute("SET LOCAL ROLE rag_experiment_reader")
        for name, setting in MODES.items():
            cursor.execute("SAVEPOINT mode")
            cursor.execute(setting)
            total = 0
            for query in queries:
                cursor.execute("SELECT id FROM item ORDER BY v <=> %s::vector LIMIT %s", (query, ASK))
                total += len(cursor.fetchall())
            result.append((name, total / len(queries)))
            cursor.execute("ROLLBACK TO SAVEPOINT mode")
    connection.rollback()
    return result


if __name__ == "__main__":
    print(f"{ROWS:,} vectors, 1% visible. The reader requests {ASK} and receives, on average:")
    for mode, average in main():
        print(f"  {mode:32}{average:5.1f}")

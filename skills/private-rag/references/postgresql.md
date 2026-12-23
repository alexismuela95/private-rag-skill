# Several users with PostgreSQL

With files, the separation depends on which folders are delivered. With PostgreSQL, each person has a user and the database hides the rows that the user may not see, in any query.

Requirements: PostgreSQL 16 or later with [pgvector](https://github.com/pgvector/pgvector) 0.8 or later, and `pip install psycopg2-binary`.

## Load

The connection uses the standard variables `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER` and `PGPASSWORD`.

```bash
python postgres.py load "PROJECT" --schema rag_f1
```

As administrator, this creates the schema `rag_f1` and one role per level: `rag_f1_public`, `rag_f1_team` and `rag_f1_engineer`. Each role includes the previous one. The administrator then creates a user for each person:

```sql
CREATE ROLE ana LOGIN IN ROLE rag_f1_team;
\password ana
```

The command `load` can be repeated. It replaces the content in a single transaction and does not touch a schema created by another program. If the levels or the model change, load the project into a new schema.

## Search

```bash
PGUSER=ana python postgres.py search "What do they do if it gets wet?" --schema rag_f1
```

The exact values are in the table `fact`, with the same permissions:

```bash
PGUSER=ana python postgres.py facts "pit stop" --schema rag_f1
```

Ana needs only the scripts: the name of the model is in the database, and the documents and the index are not used.

## Rules

- **An application must connect with the user of the reader.** If it connects as administrator, the policies are not applied.
- The administrator and the backups contain everything.
- A user without a role sees no rows.
- A reader can know how many rows are hidden, for example with `EXPLAIN ANALYZE`, but not their content.

## Before adding a vector index

The search is exact, which is sufficient for some tens of thousands of pieces. An HNSW index is faster, but it applies the permissions after selecting the nearest vectors. A reader with few permissions may receive fewer results than requested, without an error.

From pgvector 0.8, this setting makes the index continue the search:

```sql
SET hnsw.iterative_scan = strict_order;
```

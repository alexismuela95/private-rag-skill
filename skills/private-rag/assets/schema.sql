-- {schema} and {size} are filled in by postgres.py.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA {schema};
COMMENT ON SCHEMA {schema} IS 'private-rag';

CREATE TABLE {schema}.level (name text PRIMARY KEY, position integer NOT NULL UNIQUE);

CREATE TABLE {schema}.setting (model text NOT NULL);   -- the questions need the same model as the pieces

CREATE TABLE {schema}.piece (
    id      text NOT NULL,
    level   text NOT NULL REFERENCES {schema}.level (name),
    file    text NOT NULL,
    place   text NOT NULL,
    body    text NOT NULL,
    sha256  char(64) NOT NULL,          -- of the source file
    vector  vector({size}) NOT NULL,
    terms   text NOT NULL,              -- words prepared by index.tokens, the same in both versions
    words   tsvector GENERATED ALWAYS AS (to_tsvector('simple', terms)) STORED,
    PRIMARY KEY (level, id)
);
CREATE INDEX ON {schema}.piece USING gin (words);

CREATE TABLE {schema}.fact (
    level text NOT NULL REFERENCES {schema}.level (name),
    name text NOT NULL, item text NOT NULL, value text NOT NULL, unit text NOT NULL, source text NOT NULL
);

-- Each level is a role, and each role includes the previous one. A user without a role sees nothing.
CREATE FUNCTION {schema}.can_see(l text) RETURNS boolean LANGUAGE sql STABLE
SET search_path = pg_catalog AS $$ SELECT pg_has_role(current_user, '{schema}_' || l, 'USAGE') $$;

DO $$
DECLARE t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['piece', 'fact'] LOOP
        EXECUTE format('ALTER TABLE {schema}.%I ENABLE ROW LEVEL SECURITY', t);
        EXECUTE format('ALTER TABLE {schema}.%I FORCE ROW LEVEL SECURITY', t);
        EXECUTE format('CREATE POLICY read ON {schema}.%I FOR SELECT USING ({schema}.can_see(level))', t);
    END LOOP;
END $$;

-- Words and meaning, joined by position (Reciprocal Rank Fusion).
-- SECURITY INVOKER: the search has the permissions of the user who asks.
CREATE FUNCTION {schema}.search(question_terms text, q vector({size}), how_many integer DEFAULT 3,
                                word_weight float DEFAULT 1, mean_weight float DEFAULT 1)
RETURNS TABLE (level text, id text, body text, score float) LANGUAGE sql STABLE SECURITY INVOKER AS $$
    WITH any_word AS (
        SELECT replace(plainto_tsquery('simple', question_terms)::text, '&', '|')::tsquery AS query
    ), by_words AS (
        SELECT p.level, p.id, row_number() OVER (ORDER BY ts_rank_cd(p.words, w.query, 1) DESC, p.id) AS place
        FROM {schema}.piece p, any_word w WHERE p.words @@ w.query
    ), by_meaning AS (
        SELECT p.level, p.id, row_number() OVER (ORDER BY p.vector <=> q, p.id) AS place FROM {schema}.piece p
    )
    SELECT p.level, p.id, p.body,
           coalesce(word_weight / (60 + w.place), 0) + coalesce(mean_weight / (60 + m.place), 0) AS score
    FROM {schema}.piece p
    LEFT JOIN by_words w USING (level, id)
    LEFT JOIN by_meaning m USING (level, id)
    ORDER BY score DESC, p.id LIMIT how_many
$$;
REVOKE ALL ON FUNCTION {schema}.search FROM PUBLIC;

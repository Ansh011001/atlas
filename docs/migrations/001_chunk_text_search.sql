-- Adds full-text search to an existing Atlas database.
-- New databases created with docs/init_db.py already have this column.
--
-- Run once:
--   docker exec -i atlas_postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"' \
--     < docs/migrations/001_chunk_text_search.sql
--
-- Adding the generated column rewrites the chunk table, so this takes a few
-- minutes on the full corpus.

ALTER TABLE chunk
    ADD COLUMN IF NOT EXISTS text_search tsvector
    GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;

CREATE INDEX IF NOT EXISTS idx_chunk_text_search
    ON chunk USING GIN (text_search);

ANALYZE chunk;

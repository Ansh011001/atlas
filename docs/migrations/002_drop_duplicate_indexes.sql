-- Drops two indexes that duplicate others on the chunk table.
--
--   chunk_to_tsvector_idx  GIN on to_tsvector('english', text); replaced by
--                          idx_chunk_text_search on the text_search column (001).
--   unique_chunk_per_doc   same columns as chunk_document_id_ord_unique
--                          (document_id, ord), which stays.
--
-- Each extra index is rewritten on every insert and takes disk space.
--
-- Run once:
--   docker exec -i atlas_postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"' \
--     < docs/migrations/002_drop_duplicate_indexes.sql

DROP INDEX IF EXISTS chunk_to_tsvector_idx;

-- The unique index may back a table constraint; drop the constraint if so.
ALTER TABLE chunk DROP CONSTRAINT IF EXISTS unique_chunk_per_doc;
DROP INDEX IF EXISTS unique_chunk_per_doc;

"""Dense retrieval over chunk embeddings with pgvector."""

# The chunk embeddings are unit length, so cosine and L2 distance rank chunks
# the same way. The IVFFlat index is built with vector_cosine_ops, and Postgres
# only uses it for the cosine operator (<=>); ordering by L2 (<->) silently
# falls back to scanning every row.
#
# The index has 200 lists. One probe searches only the closest list and loses
# recall; on the eval set 40 probes match the exact scan (see eval/README.md).
IVFFLAT_PROBES = 40

DENSE_SQL = """
    SELECT id, document_id, text, embedding <=> %(emb)s::vector AS distance
    FROM chunk
    ORDER BY embedding <=> %(emb)s::vector
    LIMIT %(k)s
"""


def dense_search(conn, embedding: list[float], k: int = 50, probes: int = IVFFLAT_PROBES) -> list[dict]:
    """Return the ``k`` chunks closest to ``embedding`` (cosine distance)."""
    with conn.cursor() as cur:
        # SET LOCAL lasts until the end of the current transaction only.
        cur.execute("SET LOCAL ivfflat.probes = %s", (int(probes),))
        cur.execute(DENSE_SQL, {"emb": embedding, "k": k})
        rows = cur.fetchall()
    conn.rollback()  # end the read-only transaction and drop the setting
    return [
        {"chunk_id": str(r[0]), "document_id": str(r[1]), "text": r[2], "distance": float(r[3])}
        for r in rows
    ]

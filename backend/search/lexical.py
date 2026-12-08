"""Lexical retrieval with Postgres full-text search.

Uses the generated ``chunk.text_search`` column (see
docs/migrations/001_chunk_text_search.sql) and its GIN index, so nothing is
held in memory between queries.
"""

LEXICAL_SQL = """
    SELECT c.id, c.document_id, c.text,
           ts_rank_cd(c.text_search, q, 32) AS score
    FROM chunk c, websearch_to_tsquery('english', %(query)s) q
    WHERE c.text_search @@ q
    ORDER BY score DESC, c.id
    LIMIT %(k)s
"""


def lexical_search(conn, query: str, k: int = 50) -> list[dict]:
    """Return up to ``k`` chunks ranked by full-text relevance.

    ``websearch_to_tsquery`` accepts free text (quoted phrases, ``or``,
    ``-word``) and never raises on user input. A query made only of stop
    words matches nothing and returns an empty list.
    """
    with conn.cursor() as cur:
        cur.execute(LEXICAL_SQL, {"query": query, "k": k})
        rows = cur.fetchall()
    return [
        {"chunk_id": str(r[0]), "document_id": str(r[1]), "text": r[2], "score": float(r[3])}
        for r in rows
    ]

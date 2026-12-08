"""Hybrid retrieval: dense and lexical results combined with reciprocal rank fusion.

Dense search handles paraphrase; lexical search is precise on rare technical
terms and exact names. Their scores are on different scales, so they are
fused by rank instead of by score (Cormack et al., 2009).
"""
from backend.search.dense import dense_search
from backend.search.lexical import lexical_search

RRF_K = 60  # the constant from the original paper; damps the weight of top ranks


def rrf_fuse(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Fuse ranked lists of ids. Each id scores sum(1 / (k + rank)).

    Ranks start at 1. An id missing from a list adds nothing for that list.
    Ties keep the order in which ids were first seen, so results are stable.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    order = {item: i for i, item in enumerate(scores)}
    return sorted(scores.items(), key=lambda kv: (-kv[1], order[kv[0]]))


def hybrid_search(conn, query: str, embedding: list[float], k: int = 10, pool: int = 50) -> list[dict]:
    """Top ``k`` chunks after fusing the top ``pool`` from each retriever."""
    dense = dense_search(conn, embedding, k=pool)
    lexical = lexical_search(conn, query, k=pool)

    by_id = {}
    for hit in dense + lexical:
        by_id.setdefault(hit["chunk_id"], hit)
    dense_rank = {h["chunk_id"]: i for i, h in enumerate(dense, start=1)}
    lexical_rank = {h["chunk_id"]: i for i, h in enumerate(lexical, start=1)}

    fused = rrf_fuse([[h["chunk_id"] for h in dense], [h["chunk_id"] for h in lexical]])
    results = []
    for chunk_id, score in fused[:k]:
        hit = by_id[chunk_id]
        results.append({
            "chunk_id": chunk_id,
            "document_id": hit["document_id"],
            "text": hit["text"],
            "score": score,
            "dense_rank": dense_rank.get(chunk_id),
            "lexical_rank": lexical_rank.get(chunk_id),
        })
    return results

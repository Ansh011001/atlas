"""Ranking metrics for retrieval evaluation.

Relevance is judged per document: a query is answered by a paper, and any
chunk of that paper counts as a hit. Chunk-level labels would punish a
retriever for finding the right passage in a neighbouring chunk.
"""
import math


def documents_in_order(chunk_hits: list[dict]) -> list[str]:
    """Collapse ranked chunk hits into ranked document ids, first hit wins."""
    seen, docs = set(), []
    for hit in chunk_hits:
        doc = hit["document_id"]
        if doc not in seen:
            seen.add(doc)
            docs.append(doc)
    return docs


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        raise ValueError("a query needs at least one relevant document")
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for rank, doc in enumerate(ranked, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Binary-relevance nDCG: gain 1 for a relevant document, 0 otherwise."""
    dcg = sum(1.0 / math.log2(rank + 1)
              for rank, doc in enumerate(ranked[:k], start=1) if doc in relevant)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0

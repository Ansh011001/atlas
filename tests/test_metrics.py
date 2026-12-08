import math

import pytest

from eval.metrics import documents_in_order, ndcg_at_k, recall_at_k, reciprocal_rank


def test_chunks_collapse_to_documents_in_first_hit_order():
    hits = [{"document_id": d} for d in ["a", "b", "a", "c", "b"]]
    assert documents_in_order(hits) == ["a", "b", "c"]


def test_recall_counts_relevant_documents_in_the_top_k():
    assert recall_at_k(["x", "a", "y", "b"], {"a", "b"}, k=2) == 0.5
    assert recall_at_k(["x", "a", "y", "b"], {"a", "b"}, k=4) == 1.0


def test_recall_needs_a_label():
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), k=1)


def test_reciprocal_rank_uses_the_first_relevant_document():
    assert reciprocal_rank(["x", "y", "a", "b"], {"a", "b"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0


def test_ndcg_is_one_for_a_perfect_ranking():
    assert ndcg_at_k(["a", "b", "x"], {"a", "b"}, k=10) == pytest.approx(1.0)


def test_ndcg_discounts_a_late_hit():
    assert ndcg_at_k(["x", "a"], {"a"}, k=10) == pytest.approx(1 / math.log2(3))

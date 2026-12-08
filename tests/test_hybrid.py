"""Reciprocal rank fusion. Nothing here touches the database."""
import pytest

from backend.search.hybrid import RRF_K, rrf_fuse


def test_an_id_found_by_both_retrievers_wins():
    fused = rrf_fuse([["a", "b", "c"], ["c", "d"]])
    assert fused[0][0] == "c"
    assert fused[0][1] == pytest.approx(1 / (RRF_K + 3) + 1 / (RRF_K + 1))


def test_every_id_appears_once():
    fused = rrf_fuse([["a", "b"], ["b", "a", "e"]])
    ids = [item for item, _ in fused]
    assert sorted(ids) == ["a", "b", "e"]


def test_ties_keep_first_seen_order():
    fused = rrf_fuse([["x"], ["y"]])
    assert [item for item, _ in fused] == ["x", "y"]


def test_empty_lists_fuse_to_nothing():
    assert rrf_fuse([[], []]) == []
    assert rrf_fuse([["a"], []]) == [("a", 1 / (RRF_K + 1))]

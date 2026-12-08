# Retrieval evaluation

How well does Atlas find the right paper for a query, and how fast?

## Query set

`queries.jsonl` holds 104 queries, each labeled with the one paper it was
written from (`relevant_documents`).

- 111 passages were sampled at random (seed 20261025) from the body of papers
  across the four subject areas, and one query was written per passage. Seven
  passages were skipped: one not in English, three that were mostly equations,
  three too generic to point to a single paper.
- Queries describe the passage in other words. None shares a run of five words
  with its source passage, so lexical search cannot win by copying.
- Split: AI/ML 37, finance 25, transportation 21, blockchain 21.

## Metrics

Each retriever returns its top 100 chunks; these are collapsed to documents in
rank order (a document's rank is that of its best chunk).

- **Recall@10**: the labeled paper is in the top 10.
- **MRR**: mean of 1 / rank of the labeled paper (0 if not in the top 100).
- **nDCG@10**: rank-discounted gain with binary relevance.
- **Latency**: wall-clock time of the retrieval call, measured from Python
  against the local Docker database on an Apple-silicon laptop.

## Results

| Retriever | Recall@10 | MRR | nDCG@10 | Median latency |
|---|---|---|---|---|
| Dense (pgvector, cosine IVFFlat, 40 probes) | 0.962 | 0.792 | 0.833 | 17 ms |
| Lexical (Postgres full-text) | 0.375 | 0.331 | 0.341 | 1 ms |
| Hybrid (reciprocal rank fusion, k = 60) | 0.962 | 0.799 | 0.839 | 16 ms |

Dense search puts the labeled paper first for 71 of the 104 queries.

### Findings

**The vector index was not being used.** The IVFFlat index is built with
`vector_cosine_ops`, but every query ordered by L2 distance (`<->`), which that
index cannot serve, so each search scanned all 180,834 vectors (about 120 ms).
The stored embeddings are unit length, so cosine distance gives the same
ranking. Switching to `<=>` let Postgres use the index:

| Cosine index, probes | Recall@10 | MRR | Top-10 chunks shared with exact scan | Median | p95 |
|---|---|---|---|---|---|
| Exact scan (before) | 0.962 | 0.792 | 100% | 119 ms | 148 ms |
| 1 (pgvector default) | 0.712 | 0.560 | 48.7% | 8 ms | 20 ms |
| 10 | 0.942 | 0.777 | 93.3% | 5 ms | 8 ms |
| 20 | 0.952 | 0.788 | 97.0% | 8 ms | 11 ms |
| 40 | 0.962 | 0.792 | 99.6% | 14 ms | 18 ms |

40 probes keep the exact scan's scores at about an eighth of the latency.
The default of one probe would have lost a quarter of the recall.

**Hybrid search adds almost nothing here.** Postgres's `websearch_to_tsquery`
requires every query word to appear in a chunk, so lexical search found no
results at all for 62 of the 104 queries. Matching any word instead (OR) raised
lexical Recall@10 to 0.673, but fusing that with dense lowered MRR to 0.749
and nDCG@10 to 0.796. On paraphrased queries the dense model already finds the
right paper; lexical search may matter more for exact names, codes and
formulas, which this set does not test.

## Limitations

- One labeled paper per query. When another paper answers the query equally
  well, ranking it first counts as a miss. Reading the top results of the 33
  queries where dense search did not rank the labeled paper first, 13 had a
  first result that also answers the query; these judgments are not yet
  audited and are not included in the numbers above.
- The queries were written by reading the passages, not collected from users.
- 104 queries give wide error bars: a difference of 0.01 in MRR is about one
  query.

## Running it

```bash
python -m eval.run_eval              # all retrievers, k = 10; writes eval/results.json
python -m eval.run_eval --modes dense --k 20
python -m eval.index_check           # index use and probe sweep; writes eval/index_check.json
```

Both need the database running with `docs/migrations/001_chunk_text_search.sql`
applied.

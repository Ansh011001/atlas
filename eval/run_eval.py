"""Score each retriever on the labeled query set.

    python -m eval.run_eval                     # all modes, k = 10
    python -m eval.run_eval --modes hybrid --k 20

Reads eval/queries.jsonl, one JSON object per line:
    {"id": "q001", "query": "...", "relevant_documents": ["<document uuid>", ...]}

Prints a Markdown table and writes eval/results.json with per-query ranks,
so a regression can be traced to the queries that caused it.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from backend.db import get_conn
from backend.search.dense import dense_search
from backend.search.hybrid import hybrid_search
from backend.search.lexical import lexical_search
from eval.metrics import documents_in_order, ndcg_at_k, recall_at_k, reciprocal_rank

HERE = Path(__file__).parent
MODES = ("dense", "lexical", "hybrid")
CHUNK_POOL = 100  # chunks fetched per query before collapsing to documents


def load_queries(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def retrieve(conn, mode: str, query: str, embedding: list[float]) -> list[dict]:
    if mode == "dense":
        return dense_search(conn, embedding, k=CHUNK_POOL)
    if mode == "lexical":
        return lexical_search(conn, query, k=CHUNK_POOL)
    if mode == "hybrid":
        return hybrid_search(conn, query, embedding, k=CHUNK_POOL, pool=CHUNK_POOL)
    raise ValueError(f"unknown mode: {mode}")


def evaluate(queries: list[dict], modes: list[str], k: int) -> dict:
    # Imported here so the metrics and tests do not load the model.
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = model.encode([q["query"] for q in queries]).tolist()

    conn = get_conn()
    report = {"k": k, "queries": len(queries), "modes": {}}
    try:
        for mode in modes:
            rows, latencies = [], []
            for q, emb in zip(queries, embeddings):
                relevant = set(q["relevant_documents"])
                start = time.perf_counter()
                hits = retrieve(conn, mode, q["query"], emb)
                latencies.append(time.perf_counter() - start)
                ranked = documents_in_order(hits)
                first = next((i for i, d in enumerate(ranked, start=1) if d in relevant), None)
                rows.append({
                    "id": q["id"],
                    f"recall@{k}": recall_at_k(ranked, relevant, k),
                    "rr": reciprocal_rank(ranked, relevant),
                    f"ndcg@{k}": ndcg_at_k(ranked, relevant, k),
                    "first_relevant_rank": first,
                })
            report["modes"][mode] = {
                f"recall@{k}": statistics.mean(r[f"recall@{k}"] for r in rows),
                "mrr": statistics.mean(r["rr"] for r in rows),
                f"ndcg@{k}": statistics.mean(r[f"ndcg@{k}"] for r in rows),
                "median_latency_ms": 1000 * statistics.median(latencies),
                "per_query": rows,
            }
    finally:
        conn.close()
    return report


def markdown_table(report: dict) -> str:
    k = report["k"]
    lines = [f"| Retriever | Recall@{k} | MRR | nDCG@{k} | Median latency |",
             "|---|---|---|---|---|"]
    for mode, m in report["modes"].items():
        lines.append(f"| {mode} | {m[f'recall@{k}']:.3f} | {m['mrr']:.3f} | "
                     f"{m[f'ndcg@{k}']:.3f} | {m['median_latency_ms']:.0f} ms |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", type=Path, default=HERE / "queries.jsonl")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    args = parser.parse_args()

    queries = load_queries(args.queries)
    report = evaluate(queries, args.modes, args.k)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"{report['queries']} queries\n")
    print(markdown_table(report))


if __name__ == "__main__":
    main()

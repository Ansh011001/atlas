"""Check that dense search uses the vector index, and how many probes it needs.

Compares the L2 operator (<->, which the cosine index cannot serve) with the
cosine operator (<=>) at several probe counts, against the exact scan.

    python -m eval.index_check
"""
import json
import statistics
import time
from pathlib import Path

from backend.db import get_conn
from eval.metrics import documents_in_order, ndcg_at_k, recall_at_k, reciprocal_rank
from eval.run_eval import load_queries

HERE = Path(__file__).parent
SQL = """
    SELECT id, document_id, embedding {op} %(emb)s::vector AS d
    FROM chunk ORDER BY embedding {op} %(emb)s::vector LIMIT 100
"""


def run(conn, op, emb, probes):
    with conn.cursor() as cur:
        cur.execute("SET LOCAL ivfflat.probes = %s", (probes,))
        cur.execute(SQL.format(op=op), {"emb": emb})
        rows = cur.fetchall()
    conn.rollback()
    return [{"chunk_id": str(r[0]), "document_id": str(r[1])} for r in rows]


def main():
    from sentence_transformers import SentenceTransformer
    queries = load_queries(HERE / "queries.jsonl")
    embs = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").encode([q["query"] for q in queries]).tolist()
    conn = get_conn()
    out = {}
    with conn.cursor() as cur:
        cur.execute("SELECT min(vector_norm(embedding)), max(vector_norm(embedding)) FROM (SELECT embedding FROM chunk LIMIT 2000) s")
        out["stored_norm_min_max"] = cur.fetchone()
        for op in ("<->", "<=>"):
            cur.execute("EXPLAIN " + SQL.format(op=op).replace("%(emb)s", "'" + json.dumps(embs[0]).replace(" ", "") + "'"))
            out[f"plan {op}"] = [r[0] for r in cur.fetchall()]
    conn.rollback()

    exact = [run(conn, "<->", e, 1) for e in embs]  # no usable index: exact scan
    for op, probes_list in (("<->", [1]), ("<=>", [1, 5, 10, 20, 40, 200])):
        for p in probes_list:
            rows, lat, overlap = [], [], []
            for q, e, ex in zip(queries, embs, exact):
                t = time.perf_counter()
                hits = run(conn, op, e, p)
                lat.append(time.perf_counter() - t)
                ranked = documents_in_order(hits)
                rel = set(q["relevant_documents"])
                rows.append((recall_at_k(ranked, rel, 10), reciprocal_rank(ranked, rel), ndcg_at_k(ranked, rel, 10)))
                a = {h["chunk_id"] for h in hits[:10]}
                b = {h["chunk_id"] for h in ex[:10]}
                overlap.append(len(a & b) / 10)
            out[f"{op} probes={p}"] = {
                "recall@10": round(statistics.mean(r[0] for r in rows), 3),
                "mrr": round(statistics.mean(r[1] for r in rows), 3),
                "ndcg@10": round(statistics.mean(r[2] for r in rows), 3),
                "top10_chunk_overlap_with_exact": round(statistics.mean(overlap), 3),
                "median_ms": round(1000 * statistics.median(lat), 1),
                "p95_ms": round(1000 * sorted(lat)[int(0.95 * len(lat)) - 1], 1),
            }
    conn.close()
    (HERE / "index_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

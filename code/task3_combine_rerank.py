"""Task 3 - Hybrid retrieval (BM25 + dense) and cross-encoder reranking.

1. Hybrid: grid over {general, scientific} dense model x {z-score / min-max interpolation, RRF},
   computed on the *full* score matrices (not just the union of two top-100 lists).
2. Rerank: every candidate cross-encoder scores the top-30 of the best first-stage system once;
   the reranking depth k is then selected on validation (scores of a document do not depend on k).

Outputs
  predictions/t3_hybrid.trec, predictions/t3_rerank.trec
  outputs/runs/val_hybrid.trec, outputs/runs/val_rerank.trec
  outputs/metrics/task3.json
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from config import (GENERAL_MODEL, PRED_DIR, RERANK_MAX_LEN, RERANKER_CANDIDATES, RUNS_DIR, SCIENTIFIC_MODEL,
                    TOP_K, ensure_dirs, load_metrics, save_metrics, set_seed)
from data_loader import get_gold_qrels, load_claims, load_corpus
from metrics import Run, headline, retrieval_metrics, summary, write_trec_run
from retrieval import BM25, DenseIndex, fuse, to_run

ALPHAS = [round(a, 1) for a in np.arange(0.1, 1.0, 0.1)]
RRF_KS = [10, 30, 60]
RERANK_DEPTHS = [5, 10, 20, 30]


def first_stage_scores(corpus, claims_by_split):
    """BM25 + both dense retrievers -> {split: {system: (n_claims, n_docs) matrix}}."""
    texts = [d["full_text"] for d in corpus.values()]
    p = load_metrics("task1")["best_params"]
    bm25 = BM25(texts, stopwords=p["stopwords"]).set_params(p["k1"], p["b"])
    dense = {"general": DenseIndex(GENERAL_MODEL, texts).build(),
             "scientific": DenseIndex(SCIENTIFIC_MODEL, texts, batch_size=32).build()}
    out = {}
    for split, claims in claims_by_split.items():
        q = [c["claim"] for c in claims]
        out[split] = {"bm25": bm25.scores(q), **{n: idx.scores(q) for n, idx in dense.items()}}
    return out


def hybrid_grid(scores, claims, doc_ids, qrels):
    ids = [c["id"] for c in claims]
    configs = [dict(dense=d, method="linear", norm=n, alpha=a)
               for d, n, a in itertools.product(["general", "scientific"], ["zscore", "minmax"], ALPHAS)]
    configs += [dict(dense=d, method="rrf", rrf_k=k) for d, k in itertools.product(["general", "scientific"], RRF_KS)]
    rows = []
    for cfg in configs:
        fused = fuse(scores["bm25"], scores[cfg["dense"]], cfg["method"], alpha=cfg.get("alpha", 0.5),
                     norm=cfg.get("norm", "zscore"), rrf_k=cfg.get("rrf_k", 60))
        rows.append({**cfg, **headline(retrieval_metrics(qrels, to_run(fused, ids, doc_ids)))})
    return rows


def apply_hybrid(scores, cfg):
    return fuse(scores["bm25"], scores[cfg["dense"]], cfg["method"], alpha=cfg.get("alpha", 0.5),
                norm=cfg.get("norm", "zscore"), rrf_k=cfg.get("rrf_k", 60))


def ce_scores(model, claims, run: Run, corpus, depth: int):
    """Cross-encoder score for the top-`depth` docs of each claim; returns (scores, seconds)."""
    out, t0 = {}, time.perf_counter()
    for c in claims:
        docs = [d for d, _ in run[c["id"]][:depth]]
        s = model.predict([(c["claim"], corpus[d]["full_text"]) for d in docs], batch_size=16,
                          show_progress_bar=False)
        out[c["id"]] = dict(zip(docs, np.asarray(s, dtype=np.float64).reshape(len(docs), -1)[:, -1]))
    return out, time.perf_counter() - t0


def rerank(run: Run, scores, k: int) -> Run:
    """Top-k in reranker order, ranks k+1..100 keep first-stage order (scores kept non-increasing)."""
    out = {}
    for qid, docs in run.items():
        head = sorted(((d, scores[qid][d]) for d, _ in docs[:k]), key=lambda x: -x[1])
        floor = head[-1][1]
        tail = [(d, floor - 1e-3 * i) for i, (d, _) in enumerate(docs[k:TOP_K], 1)]
        out[qid] = head + tail
    return out


def main():
    import argparse

    from sentence_transformers import CrossEncoder

    ap = argparse.ArgumentParser()
    ap.add_argument("--rerankers", nargs="+", default=RERANKER_CANDIDATES, help="cross-encoders to compare")
    args = ap.parse_args()
    print("=== Task 3: Hybrid retrieval + cross-encoder reranking ===")

    ensure_dirs()
    set_seed()
    corpus = load_corpus()
    doc_ids = list(corpus)
    val, ev = load_claims("val"), load_claims("eval")
    qrels = get_gold_qrels(val)
    scores = first_stage_scores(corpus, {"val": val, "eval": ev})
    vids, eids = [c["id"] for c in val], [c["id"] for c in ev]

    # ------------------------------------------------------------------ 1. hybrid
    grid = hybrid_grid(scores["val"], val, doc_ids, qrels)
    best_cfg = max(grid, key=lambda r: r["nDCG@10"])
    best_cfg = {k: best_cfg[k] for k in ("dense", "method", "norm", "alpha", "rrf_k") if k in best_cfg}
    best_general = max((r for r in grid if r["dense"] == "general"), key=lambda r: r["nDCG@10"])
    val_hybrid = to_run(apply_hybrid(scores["val"], best_cfg), vids, doc_ids)
    eval_hybrid = to_run(apply_hybrid(scores["eval"], best_cfg), eids, doc_ids)
    m_hybrid = retrieval_metrics(qrels, val_hybrid)
    print(f"best hybrid {best_cfg}: {summary(m_hybrid)}")

    t0 = time.perf_counter()
    for i in range(len(val)):
        to_run(apply_hybrid({k: v[i:i + 1] for k, v in scores["val"].items()}, best_cfg), vids[i:i + 1], doc_ids)
    fusion_ms = (time.perf_counter() - t0) / len(val) * 1000
    t1, t2 = load_metrics("task1"), load_metrics("task2")
    hybrid_latency = t1["query_latency_ms"] + t2[best_cfg["dense"]]["query_latency_ms"] + fusion_ms

    write_trec_run(val_hybrid, RUNS_DIR / "val_hybrid.trec", "val_hybrid")
    write_trec_run(eval_hybrid, PRED_DIR / "t3_hybrid.trec", "t3_hybrid")

    # ------------------------------------------------------------------ 2. rerank the best first stage
    first_stage = {"bm25": t1["val"]["nDCG@10"], "dense_general": t2["general"]["val"]["nDCG@10"],
                   "dense_scientific": t2["scientific"]["val"]["nDCG@10"], "hybrid": m_hybrid["nDCG@10"]}
    print(f"first-stage validation nDCG@10: {first_stage}")
    assert max(first_stage, key=first_stage.get) == "hybrid", "reranker expects the hybrid to be the best first stage"

    rerank_table, ce_cache = [], {}
    for name in args.rerankers:
        print(f"\nscoring top-{max(RERANK_DEPTHS)} validation candidates with {name} ...")
        model = CrossEncoder(name, max_length=RERANK_MAX_LEN, device="cpu")
        s, secs = ce_scores(model, val, val_hybrid, corpus, max(RERANK_DEPTHS))
        per_doc_ms = secs / (len(val) * max(RERANK_DEPTHS)) * 1000
        ce_cache[name] = (model, s)
        for k in RERANK_DEPTHS:
            m = retrieval_metrics(qrels, rerank(val_hybrid, s, k))
            rerank_table.append({"model": name, "k": k, **headline(m), "val_scoring_ms_per_doc": round(per_doc_ms, 1)})
            print(f"  k={k:<3d} {summary(m)}")

    best_rr = max(rerank_table, key=lambda r: r["nDCG@10"])
    model, s = ce_cache[best_rr["model"]]
    val_rerank = rerank(val_hybrid, s, best_rr["k"])
    m_rerank = retrieval_metrics(qrels, val_rerank)
    write_trec_run(val_rerank, RUNS_DIR / "val_rerank.trec", "val_rerank")

    print(f"\nreranking eval claims with {best_rr['model']} (k={best_rr['k']}) ...")
    s_eval, secs = ce_scores(model, ev, eval_hybrid, corpus, best_rr["k"])
    rerank_latency = secs / len(ev) * 1000
    write_trec_run(rerank(eval_hybrid, s_eval, best_rr["k"]), PRED_DIR / "t3_rerank.trec", "t3_rerank")
    print(f"rerank latency: {rerank_latency:.0f} ms/query (on top of the hybrid's {hybrid_latency:.1f} ms)")

    save_metrics("task3", {
        "hybrid": {"config": best_cfg, "val": headline(m_hybrid), "per_query_ndcg": m_hybrid["per_query_ndcg"],
                   "query_latency_ms": round(hybrid_latency, 2), "fusion_overhead_ms": round(fusion_ms, 3),
                   "best_with_general_dense": best_general},
        "hybrid_grid": grid,
        "first_stage_val_ndcg10": first_stage,
        "rerank": {"model": best_rr["model"], "k": best_rr["k"], "val": headline(m_rerank),
                   "per_query_ndcg": m_rerank["per_query_ndcg"],
                   "query_latency_ms": round(rerank_latency, 1)},
        "rerank_grid": rerank_table,
    })


if __name__ == "__main__":
    main()

"""Task 1 - Lexical baseline: BM25 tuned on the validation split.

Outputs
  predictions/val_bm25.trec, predictions/t1_bm25.trec
  outputs/metrics/task1.json   (grid, best params, validation metrics, corpus stats)
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from config import PRED_DIR, ensure_dirs, save_metrics
from data_loader import get_gold_qrels, load_claims, load_corpus
from metrics import headline, retrieval_metrics, summary, write_trec_run
from retrieval import BM25, to_run, tokenize

K1_GRID = [0.6, 0.9, 1.2, 1.5, 1.8, 2.1]
B_GRID = [0.3, 0.45, 0.6, 0.75, 0.9]


def corpus_stats(corpus, splits):
    lens = np.array([len(tokenize(d["full_text"])) for d in corpus.values()])
    stats = {"n_docs": len(corpus), "doc_tokens_mean": float(lens.mean()),
             "doc_tokens_p95": float(np.percentile(lens, 95))}
    for name, claims in splits.items():
        with_ev = [c for c in claims if c["evidence"]]
        stats[name] = {"n_claims": len(claims), "with_evidence": len(with_ev),
                       "nei": len(claims) - len(with_ev),
                       "claim_tokens_mean": float(np.mean([len(tokenize(c["claim"])) for c in claims]))}
    return stats


def build_bm25(corpus, stopwords: bool, k1: float, b: float) -> BM25:
    return BM25([d["full_text"] for d in corpus.values()], stopwords=stopwords).set_params(k1, b)


def main():
    print("=== Task 1: BM25 lexical baseline ===")
    ensure_dirs()
    corpus = load_corpus()
    doc_ids = list(corpus)
    val, ev = load_claims("val"), load_claims("eval")
    qrels = get_gold_qrels(val)
    stats = corpus_stats(corpus, {"train": load_claims("train"), "val": val, "eval": ev})
    print(f"corpus: {stats['n_docs']} docs, {stats['doc_tokens_mean']:.0f} tokens/doc on average")

    grid, best = [], None
    for stopwords in (False, True):
        t0 = time.perf_counter()
        bm25 = BM25([d["full_text"] for d in corpus.values()], stopwords=stopwords)
        build_sec = time.perf_counter() - t0
        for k1, b in itertools.product(K1_GRID, B_GRID):
            m = retrieval_metrics(qrels, to_run(bm25.set_params(k1, b).scores([c["claim"] for c in val]),
                                                [c["id"] for c in val], doc_ids))
            grid.append({"stopwords": stopwords, "k1": k1, "b": b, **headline(m)})
            if best is None or m["nDCG@10"] > best[0]["nDCG@10"]:
                best = (m, {"stopwords": stopwords, "k1": k1, "b": b, "index_time_sec": build_sec})
    m, params = best
    print(f"best: {params}  ->  {summary(m)}")

    bm25 = build_bm25(corpus, params["stopwords"], params["k1"], params["b"])
    t0 = time.perf_counter()
    for c in val:
        bm25.scores([c["claim"]])
    latency_ms = (time.perf_counter() - t0) / len(val) * 1000

    write_trec_run(to_run(bm25.scores([c["claim"] for c in val]), [c["id"] for c in val], doc_ids),
                   PRED_DIR / "val_bm25.trec", "val_bm25")
    write_trec_run(to_run(bm25.scores([c["claim"] for c in ev]), [c["id"] for c in ev], doc_ids),
                   PRED_DIR / "t1_bm25.trec", "t1_bm25")
    print("saved predictions/val_bm25.trec, predictions/t1_bm25.trec")

    save_metrics("task1", {"best_params": params, "val": headline(m), "query_latency_ms": round(latency_ms, 2),
                           "per_query_ndcg": m["per_query_ndcg"], "grid": grid, "data_stats": stats})


if __name__ == "__main__":
    main()

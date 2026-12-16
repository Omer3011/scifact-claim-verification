"""Assemble results.json (graded template) and outputs/ablation.md from measured metrics.

Nothing here is typed by hand: every number is read from outputs/metrics/task*.json.
"""
from __future__ import annotations

import json

from config import ROOT, SEED, load_metrics, OUT_DIR


def q1_examples(t1, t2, n=2):
    bm, gen = t1["per_query_ndcg"], t2["general"]["per_query_ndcg"]
    diff = sorted(((bm[q] - gen[q], int(q)) for q in bm), reverse=True)
    return [q for _, q in diff[:n]], [q for _, q in diff[::-1][:n]]


def main():
    t1, t2, t3, t4, t5 = (load_metrics(f"task{i}") for i in range(1, 6))
    path = ROOT / "results.json"
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    hc = t3["hybrid"]["config"]
    hybrid_desc = (f"RRF (k={hc['rrf_k']})" if hc["method"] == "rrf" else
                   f"Linear interpolation of {hc['norm']}-normalised scores (alpha={hc['alpha']} BM25, "
                   f"{1 - hc['alpha']:.1f} dense)") + f", BM25 + {t2[hc['dense']]['model']}, full-corpus scores"
    v5 = t5["variants"][t5["chosen_variant"]]
    bm25_wins, general_wins = q1_examples(t1, t2)
    p = t1["best_params"]

    results = {
        **{k: existing[k] for k in ("name", "roll_no") if k in existing},
        "seed": SEED,
        "gpu_used": "None (CPU only)",
        "task1": {
            "bm25_settings": f"Okapi BM25 (vectorised, Lucene IDF), k1={p['k1']}, b={p['b']}, "
                             f"regex word tokens, stopwords {'removed' if p['stopwords'] else 'kept'}",
            "val_ndcg10": t1["val"]["nDCG@10"],
        },
        "task2": {
            "general_model": t2["general"]["model"],
            "scientific_model": t2["scientific"]["model"],
            "val_ndcg10_general": t2["general"]["val"]["nDCG@10"],
            "val_ndcg10_scientific": t2["scientific"]["val"]["nDCG@10"],
            "index_time_sec": {k: t2[k]["index_time_sec"] for k in ("general", "scientific")},
            "query_latency_ms": {k: t2[k]["query_latency_ms"] for k in ("general", "scientific")},
            "memory_mb": {k: t2[k]["memory_mb"]["total_mb"] for k in ("general", "scientific")},
        },
        "task3": {
            "hybrid_method": hybrid_desc,
            "reranker_model": t3["rerank"]["model"],
            "rerank_top_k": t3["rerank"]["k"],
            "val_ndcg10_hybrid": t3["hybrid"]["val"]["nDCG@10"],
            "val_ndcg10_rerank": t3["rerank"]["val"]["nDCG@10"],
            "rerank_query_latency_ms": t3["rerank"]["query_latency_ms"],
        },
        "task4": {
            "base_model": t4["base_model"],
            "val_ndcg10_random_negatives": t4["random"]["val"]["nDCG@10"],
            "val_ndcg10_hard_negatives": t4["hard"]["val"]["nDCG@10"],
        },
        "task5": {
            "retriever_used": f"{t5['retriever']} (highest validation nDCG@10 = "
                              f"{t5['retriever_val_ndcg10'][t5['retriever']]:.4f}; top-{t5['n_docs_examined']} abstracts "
                              f"verified)",
            "nli_model": t5["nli_model"],
            "zero_shot_or_finetuned": "fine-tuned" if t5["chosen_variant"] == "fine-tuned" else "zero-shot",
            "val_f1": v5["val_f1"],
        },
        "report_q1": {"bm25_wins": bm25_wins, "general_wins": general_wins},
    }
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")

    rows = [
        ("BM25 (tuned)", "t1_bm25", t1["val"], f"{t1['query_latency_ms']:.1f}"),
        ("Dense - MiniLM-L6 (general)", "t2_general", t2["general"]["val"], f"{t2['general']['query_latency_ms']:.1f}"),
        ("Dense - S-PubMedBERT (biomedical)", "t2_scientific", t2["scientific"]["val"],
         f"{t2['scientific']['query_latency_ms']:.1f}"),
        ("Hybrid BM25 + dense", "t3_hybrid", t3["hybrid"]["val"], f"{t3['hybrid']['query_latency_ms']:.1f}"),
        (f"+ cross-encoder rerank (top-{t3['rerank']['k']})", "t3_rerank", t3["rerank"]["val"],
         f"{t3['hybrid']['query_latency_ms'] + t3['rerank']['query_latency_ms']:.0f}"),
        ("Fine-tuned bi-encoder, random negatives", "t4_random", t4["random"]["val"], "-"),
        ("Fine-tuned bi-encoder, hard negatives", "t4_hard", t4["hard"]["val"], "-"),
    ]
    lines = ["| System | Run | nDCG@10 | Recall@100 | MRR | Latency (ms/query, CPU) |",
             "|---|---|---:|---:|---:|---:|"]
    lines += [f"| {a} | `{b}` | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | {m['MRR']:.4f} | {lat} |"
              for a, b, m, lat in rows]
    (OUT_DIR / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

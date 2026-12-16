"""Task 2 - Dense retrieval with a general and a biomedical bi-encoder.

Index time, single-query latency and memory are *measured* here and stored in
outputs/metrics/task2.json (index time is cached alongside the embeddings).

Outputs
  predictions/val_general.trec, predictions/t2_general.trec, predictions/t2_scientific.trec
  outputs/runs/val_scientific.trec
"""
from __future__ import annotations

from config import GENERAL_MODEL, PRED_DIR, RUNS_DIR, SCIENTIFIC_MODEL, ensure_dirs, save_metrics, set_seed
from data_loader import get_gold_qrels, load_claims, load_corpus
from metrics import headline, retrieval_metrics, summary, write_trec_run
from retrieval import DenseIndex, to_run

MODELS = {
    "general": (GENERAL_MODEL, 64),
    "scientific": (SCIENTIFIC_MODEL, 32),
}


def main():
    print("=== Task 2: Dense retrieval ===")
    ensure_dirs()
    set_seed()
    corpus = load_corpus()
    doc_ids, texts = list(corpus), [d["full_text"] for d in corpus.values()]
    val, ev = load_claims("val"), load_claims("eval")
    qrels = get_gold_qrels(val)
    report = {}

    for name, (model_name, bs) in MODELS.items():
        print(f"\n--- {name}: {model_name} ---")
        index = DenseIndex(model_name, texts, batch_size=bs).build()
        val_run = to_run(index.scores([c["claim"] for c in val]), [c["id"] for c in val], doc_ids)
        eval_run = to_run(index.scores([c["claim"] for c in ev]), [c["id"] for c in ev], doc_ids)
        m = retrieval_metrics(qrels, val_run)
        latency = index.query_latency_ms([c["claim"] for c in val])
        mem = index.memory_mb()
        print(f"val {summary(m)}")
        print(f"index {index.index_time_sec:.1f}s | latency {latency:.1f} ms/query | memory {mem}")

        val_path = PRED_DIR / "val_general.trec" if name == "general" else RUNS_DIR / f"val_{name}.trec"
        write_trec_run(val_run, val_path, val_path.stem)
        write_trec_run(eval_run, PRED_DIR / f"t2_{name}.trec", f"t2_{name}")
        report[name] = {"model": model_name, "val": headline(m), "per_query_ndcg": m["per_query_ndcg"],
                        "index_time_sec": round(index.index_time_sec, 1),
                        "query_latency_ms": round(latency, 2), "memory_mb": mem}

    save_metrics("task2", report)


if __name__ == "__main__":
    main()

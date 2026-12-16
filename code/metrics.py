"""Retrieval / verification metrics and TREC run-file I/O."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from config import TOP_K

Run = Dict[int, List[Tuple[int, float]]]          # claim_id -> [(doc_id, score), ...] best first


def doc_lists(run: Run) -> Dict[int, List[int]]:
    return {qid: [d for d, _ in docs] for qid, docs in run.items()}


def ndcg_at_k(ranked: Sequence[int], gold: Set[int], k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in gold)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(gold))))
    return dcg / idcg if idcg else 0.0


def retrieval_metrics(qrels: Dict[int, Set[int]], run: Run | Dict[int, List[int]],
                      k_ndcg: int = 10, k_recall: int = 100) -> Dict[str, object]:
    """nDCG@k, Recall@k and MRR averaged over claims with at least one gold document
    (the same convention used by the official grader)."""
    ndcgs, recalls, rrs, per_query = [], [], [], {}
    for qid, gold in qrels.items():
        if not gold:
            continue
        ranked = run.get(qid, [])
        if ranked and isinstance(ranked[0], tuple):
            ranked = [d for d, _ in ranked]
        n = ndcg_at_k(ranked, gold, k_ndcg)
        ndcgs.append(n)
        per_query[qid] = n
        recalls.append(len(set(ranked[:k_recall]) & gold) / len(gold))
        rrs.append(next((1.0 / (i + 1) for i, d in enumerate(ranked[:k_recall]) if d in gold), 0.0))
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0  # noqa: E731
    return {f"nDCG@{k_ndcg}": mean(ndcgs), f"Recall@{k_recall}": mean(recalls),
            "MRR": mean(rrs), "per_query_ndcg": per_query}


def summary(m: Dict[str, object]) -> str:
    return f"nDCG@10={m['nDCG@10']:.4f}  Recall@100={m['Recall@100']:.4f}  MRR={m['MRR']:.4f}"


def headline(m: Dict[str, object]) -> Dict[str, float]:
    return {k: round(float(v), 4) for k, v in m.items() if k != "per_query_ndcg"}


def write_trec_run(run: Run, path: Path, run_name: str, top_k: int = TOP_K) -> None:
    """Write `claim_id Q0 doc_id rank score run_name`, exactly `top_k` unique docs per claim,
    with non-increasing scores (ties allowed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for qid in sorted(run):
            seen, rows, last = set(), [], float("inf")
            for doc_id, score in run[qid]:
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                last = min(float(score), last)
                rows.append((doc_id, last))
                if len(rows) == top_k:
                    break
            if len(rows) != top_k:
                raise ValueError(f"claim {qid}: only {len(rows)} unique docs, expected {top_k}")
            for rank, (doc_id, score) in enumerate(rows, 1):
                f.write(f"{qid} Q0 {doc_id} {rank} {score:.6f} {run_name}\n")


def read_trec_run(path: Path) -> Run:
    run: Dict[int, List[Tuple[int, int, float]]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) == 6:
                run.setdefault(int(p[0]), []).append((int(p[3]), int(p[2]), float(p[4])))
    return {q: [(d, s) for _, d, s in sorted(rows)] for q, rows in run.items()}


def prf1(pred: Iterable[Tuple], gold: Iterable[Tuple]) -> Tuple[float, float, float]:
    """Micro precision / recall / F1 over sets of (claim, doc, label) triples."""
    pred, gold = set(pred), set(gold)
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f

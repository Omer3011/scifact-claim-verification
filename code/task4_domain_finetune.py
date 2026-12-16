"""Task 4 - Domain fine-tuning of a bi-encoder on the training claims.

Two runs from the same pretrained checkpoint, identical except for the negatives:
  * random  - in-batch negatives only (MultipleNegativesRankingLoss)
  * hard    - in-batch negatives + one hard negative per pair, mined from our own
              Task 1-2 systems (tuned BM25 + dense hybrid), re-sampled every epoch

Over-fitting check: after every epoch the corpus is re-encoded and validation
nDCG@10 is measured next to the training loss; the best epoch is kept
(early stopping on validation nDCG@10, as allowed by the task rules).

Outputs
  predictions/t4_random.trec, predictions/t4_hard.trec
  outputs/metrics/task4.json  (per-epoch loss / validation curves)
"""
from __future__ import annotations

import argparse
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from config import (GENERAL_MODEL, PRED_DIR, RUNS_DIR, SCIENTIFIC_MODEL, SEED, ensure_dirs, load_metrics, save_metrics,
                    set_seed)
from data_loader import get_gold_qrels, gold_docs, load_claims, load_corpus
from metrics import headline, retrieval_metrics, summary, write_trec_run
from retrieval import BM25, DenseIndex, fuse, to_run

BASES = {"general": GENERAL_MODEL, "scientific": SCIENTIFIC_MODEL}
HARD_NEG_POOL = 20          # sample hard negatives from the top-20 non-gold hybrid results
SCALE = 20.0                # cosine-similarity temperature (sentence-transformers default)


def mine_hard_negatives(train, corpus, base_index: DenseIndex):
    """claim_id -> ranked list of non-gold doc_ids from the Task 1-3 hybrid retriever."""
    doc_ids = list(corpus)
    p = load_metrics("task1")["best_params"]
    cfg = load_metrics("task3")["hybrid"]["config"]
    bm25 = BM25([d["full_text"] for d in corpus.values()], stopwords=p["stopwords"]).set_params(p["k1"], p["b"])
    q = [c["claim"] for c in train]
    fused = fuse(bm25.scores(q), base_index.scores(q), cfg["method"], alpha=cfg.get("alpha", 0.5),
                 norm=cfg.get("norm", "zscore"), rrf_k=cfg.get("rrf_k", 60))
    run = to_run(fused, [c["id"] for c in train], doc_ids, k=HARD_NEG_POOL + 10)
    return {c["id"]: [d for d, _ in run[c["id"]] if d not in gold_docs(c)][:HARD_NEG_POOL] for c in train}


def embed(model, texts):
    feats = model.tokenize(list(texts))
    feats = {k: v.to(model.device) if torch.is_tensor(v) else v for k, v in feats.items()}
    return F.normalize(model(feats)["sentence_embedding"], dim=-1)


def train_epoch(model, pairs, corpus, optimizer, scheduler, batch_size, hard_negs=None):
    """One epoch of MNRL. Other positives of the *same* claim are masked out so they
    are never treated as negatives (claims can have several gold abstracts)."""
    model.train()
    random.shuffle(pairs)
    losses = []
    for i in range(0, len(pairs) - batch_size + 1, batch_size):
        batch = pairs[i:i + batch_size]
        qids = torch.tensor([q for q, _, _ in batch])
        q = embed(model, [c for _, c, _ in batch])
        cands = [corpus[d]["full_text"] for _, _, d in batch]
        same_claim = qids[:, None] == qids[None, :]
        mask = same_claim & ~torch.eye(len(batch), dtype=torch.bool)
        if hard_negs is not None:
            cands += [corpus[random.choice(hard_negs[qid])]["full_text"] for qid, _, _ in batch]
            mask = torch.cat([mask, torch.zeros_like(mask)], dim=1)
        sims = SCALE * q @ embed(model, cands).T
        loss = F.cross_entropy(sims.masked_fill(mask, -1e4), torch.arange(len(batch)))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
    model.eval()
    return float(np.mean(losses))


def finetune(variant, base_name, train_pairs, hard_negs, corpus, val, ev, qrels, epochs, lr, batch_size):
    from sentence_transformers import SentenceTransformer

    set_seed(SEED)
    doc_ids, texts = list(corpus), [d["full_text"] for d in corpus.values()]
    model = SentenceTransformer(base_name, device="cpu")
    model.max_seq_length = 256
    steps = epochs * (len(train_pairs) // batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(1, int(0.1 * steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (steps - s) / max(1, steps - warmup))))

    curve, best, t0 = [], None, time.perf_counter()
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_pairs, corpus, optimizer, scheduler, batch_size,
                           hard_negs if variant == "hard" else None)
        with torch.no_grad():
            index = DenseIndex(base_name, texts, model=model)
            index.emb = index.encode(texts, batch_size=64)
            val_run = to_run(index.scores([c["claim"] for c in val]), [c["id"] for c in val], doc_ids)
        m = retrieval_metrics(qrels, val_run)
        curve.append({"epoch": epoch, "train_loss": round(loss, 4), **headline(m)})
        print(f"[{variant}] epoch {epoch}: loss={loss:.4f}  val {summary(m)}")
        if best is None or m["nDCG@10"] > best["metrics"]["nDCG@10"]:
            with torch.no_grad():
                eval_run = to_run(index.scores([c["claim"] for c in ev]), [c["id"] for c in ev], doc_ids)
            best = {"epoch": epoch, "metrics": m, "eval_run": eval_run, "val_run": val_run}

    write_trec_run(best["eval_run"], PRED_DIR / f"t4_{variant}.trec", f"t4_{variant}")
    write_trec_run(best["val_run"], RUNS_DIR / f"val_t4_{variant}.trec", f"val_t4_{variant}")
    return {"best_epoch": best["epoch"], "val": headline(best["metrics"]),
            "per_query_ndcg": best["metrics"]["per_query_ndcg"], "curve": curve,
            "train_time_sec": round(time.perf_counter() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", choices=BASES, default="general", help="pretrained bi-encoder to fine-tune")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    print(f"=== Task 4: domain fine-tuning ({BASES[args.base]}) ===")
    ensure_dirs()
    set_seed()
    corpus = load_corpus()
    train, val, ev = load_claims("train"), load_claims("val"), load_claims("eval")
    qrels = get_gold_qrels(val)

    pairs = [(c["id"], c["claim"], d) for c in train for d in sorted(gold_docs(c)) if d in corpus]
    base_index = DenseIndex(BASES[args.base], [d["full_text"] for d in corpus.values()],
                            batch_size=32 if args.base == "scientific" else 64).build()
    hard_negs = mine_hard_negatives(train, corpus, base_index)
    base_val = retrieval_metrics(qrels, to_run(base_index.scores([c["claim"] for c in val]),
                                               [c["id"] for c in val], list(corpus)))
    print(f"{len(pairs)} (claim, gold abstract) training pairs; base model val {summary(base_val)}")

    report = {"base_model": BASES[args.base], "base_val": headline(base_val), "n_train_pairs": len(pairs),
              "hparams": {"epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
                          "scale": SCALE, "hard_negative_pool": HARD_NEG_POOL, "warmup": 0.1}}
    for variant in ("random", "hard"):
        report[variant] = finetune(variant, BASES[args.base], list(pairs), hard_negs, corpus, val, ev, qrels,
                                   args.epochs, args.lr, args.batch_size)
    save_metrics("task4", report)


if __name__ == "__main__":
    main()

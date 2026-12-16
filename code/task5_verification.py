"""Task 5 - Claim verification with an NLI cross-encoder + error analysis.

Pipeline per claim
  1. take the top-N abstracts of the best retriever (highest validation nDCG@10 across Tasks 1-4)
  2. score every abstract sentence and every adjacent 2-sentence window against the claim
     (premise = evidence window, hypothesis = claim)
  3. abstract-level evidence = max entailment / max contradiction probability over windows
  4. thresholds tau_support, tau_contradict and max-docs-per-claim are tuned on validation;
     an unbiased estimate is also reported with 5-fold cross-validation over validation claims

NLI model: `cross-encoder/nli-deberta-v3-small`, used zero-shot and fine-tuned on the
*training* claims' rationale sentences; the variant with the better validation F1 is kept.

Outputs
  predictions/t5_verification.csv, predictions/t5_val_verification.csv, predictions/t5_val_errors.csv
  outputs/metrics/task5.json
"""
from __future__ import annotations

import argparse
import csv
import itertools
import random
import re
import time
from collections import Counter

import numpy as np
import torch

from config import CACHE_DIR, NLI_BASE_MODEL, PRED_DIR, RUNS_DIR, SEED, ensure_dirs, load_metrics, save_metrics, \
    set_seed
from data_loader import gold_docs, gold_pairs, gold_rationales, load_claims, load_corpus
from metrics import prf1, read_trec_run

N_DOCS = 5                                            # abstracts examined per claim
TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
MAX_DOCS = [1, 2, 3]

# --------------------------------------------------------------------------- retriever choice
RETRIEVERS = {   # name -> (validation run, evaluation run, metrics lookup)
    "bm25": ("predictions/val_bm25.trec", "predictions/t1_bm25.trec", lambda: load_metrics("task1")["val"]),
    "dense_general": ("predictions/val_general.trec", "predictions/t2_general.trec",
                      lambda: load_metrics("task2")["general"]["val"]),
    "dense_scientific": ("outputs/runs/val_scientific.trec", "predictions/t2_scientific.trec",
                         lambda: load_metrics("task2")["scientific"]["val"]),
    "hybrid": ("outputs/runs/val_hybrid.trec", "predictions/t3_hybrid.trec",
               lambda: load_metrics("task3")["hybrid"]["val"]),
    "rerank": ("outputs/runs/val_rerank.trec", "predictions/t3_rerank.trec",
               lambda: load_metrics("task3")["rerank"]["val"]),
    "t4_random": ("outputs/runs/val_t4_random.trec", "predictions/t4_random.trec",
                  lambda: load_metrics("task4")["random"]["val"]),
    "t4_hard": ("outputs/runs/val_t4_hard.trec", "predictions/t4_hard.trec",
                lambda: load_metrics("task4")["hard"]["val"]),
}


def best_retriever():
    from config import ROOT

    scores = {}
    for name, (_, _, get) in RETRIEVERS.items():
        try:
            scores[name] = get()["nDCG@10"]
        except (FileNotFoundError, KeyError):
            continue
    name = max(scores, key=scores.get)
    val_path, eval_path, _ = RETRIEVERS[name]
    return name, scores, read_trec_run(ROOT / val_path), read_trec_run(ROOT / eval_path)


# --------------------------------------------------------------------------- NLI scoring
def windows(sentences):
    """Single sentences plus overlapping 2-sentence windows (catches evidence split over sentences)."""
    return sentences + [f"{a} {b}" for a, b in zip(sentences, sentences[1:])]


def label_index(model):
    m = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    return m["entailment"], m["contradiction"], m["neutral"]


@torch.no_grad()
def nli_probs(model, tok, pairs, batch_size=64, max_len=256):
    out = []
    for i in range(0, len(pairs), batch_size):
        p, h = zip(*pairs[i:i + batch_size])
        enc = tok(list(p), list(h), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        out.append(torch.softmax(model(**enc).logits, -1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 3))


def score_claims(claims, run, corpus, model, tok):
    """claim_id -> [(doc_id, p_support, p_contradict)] for the top-N retrieved abstracts."""
    iE, iC, _ = label_index(model)
    pairs, owners = [], []
    for c in claims:
        for d, _ in run[c["id"]][:N_DOCS]:
            for w in windows(corpus[d]["sentences"] or [corpus[d]["title"]]):
                pairs.append((w, c["claim"]))
                owners.append((c["id"], d))
    probs = nli_probs(model, tok, pairs)
    best = {}
    for (qid, d), p in zip(owners, probs):
        e, x = best.get((qid, d), (0.0, 0.0))
        best[(qid, d)] = (max(e, float(p[iE])), max(x, float(p[iC])))
    return {c["id"]: [(d, *best[(c["id"], d)]) for d, _ in run[c["id"]][:N_DOCS]] for c in claims}


def decide(scores, tau_s, tau_c, max_docs):
    preds = {}
    for qid, rows in scores.items():
        cand = []
        for d, e, x in rows:
            if e >= x and e >= tau_s:
                cand.append((d, "SUPPORT", e))
            elif x > e and x >= tau_c:
                cand.append((d, "CONTRADICT", x))
        preds[qid] = sorted(cand, key=lambda t: -t[2])[:max_docs]
    return preds


def triples(preds):
    return {(q, d, lab) for q, rows in preds.items() for d, lab, _ in rows}


def gold_triples(claims):
    return {(c["id"], d, lab) for c in claims for d, lab in gold_pairs(c)}


def tune(scores, claims):
    gold, best = gold_triples(claims), None
    for ts, tc, m in itertools.product(TAUS, TAUS, MAX_DOCS):
        f = prf1(triples(decide(scores, ts, tc, m)), gold)[2]
        if best is None or f > best[0]:
            best = (f, ts, tc, m)
    return best[1:]


def cross_validated_f1(scores, claims, folds=5):
    """Thresholds tuned on 4/5 of validation, applied to the held-out 1/5 (repeated over folds)."""
    ids = [c["id"] for c in claims]
    random.Random(SEED).shuffle(ids)
    pred, gold = set(), set()
    for k in range(folds):
        held = set(ids[k::folds])
        fit = [c for c in claims if c["id"] not in held]
        ts, tc, m = tune({q: scores[q] for q in scores if q not in held}, fit)
        pred |= triples(decide({q: scores[q] for q in held}, ts, tc, m))
        gold |= gold_triples([c for c in claims if c["id"] in held])
    return prf1(pred, gold)


# --------------------------------------------------------------------------- NLI fine-tuning
def build_nli_train(train, corpus, run, rng):
    """(premise, claim, label) from training rationales + neutral sentences."""
    ex = []
    for c in train:
        rationale_docs = set()
        for d, lab, sents in gold_rationales(c):
            if d not in corpus or not sents:
                continue
            rationale_docs.add(d)
            s = corpus[d]["sentences"]
            target = "entailment" if lab == "SUPPORT" else "contradiction"
            ex.append((" ".join(s[i] for i in sents if i < len(s)), c["claim"], target))
            ex += [(s[i], c["claim"], target) for i in sents if i < len(s)]
            others = [x for i, x in enumerate(s) if i not in sents]
            ex += [(x, c["claim"], "neutral") for x in rng.sample(others, min(2, len(others)))]
        # retrieved abstracts that are not evidence -> neutral (teaches the model to abstain)
        for d, _ in run.get(c["id"], [])[:3]:
            if d not in rationale_docs and corpus[d]["sentences"]:
                ex.append((rng.choice(corpus[d]["sentences"]), c["claim"], "neutral"))
    rng.shuffle(ex)
    return ex


def finetune_nli(train, corpus, run, epochs=2, lr=2e-5, batch_size=16):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    out_dir = CACHE_DIR / "nli_finetuned"
    tok = AutoTokenizer.from_pretrained(NLI_BASE_MODEL)
    if (out_dir / "config.json").exists():
        return AutoModelForSequenceClassification.from_pretrained(out_dir).eval(), tok, None
    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_BASE_MODEL)
    label2id = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    data = build_nli_train(train, corpus, run, random.Random(SEED))
    counts = Counter(lab for _, _, lab in data)
    print(f"NLI fine-tuning on {len(data)} pairs {dict(counts)}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * (len(data) // batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, 1 - s / steps))
    log, t0 = [], time.perf_counter()
    model.train()
    for ep in range(epochs):
        random.Random(SEED + ep).shuffle(data)
        losses = []
        for i in range(0, len(data) - batch_size + 1, batch_size):
            p, h, y = zip(*data[i:i + batch_size])
            enc = tok(list(p), list(h), truncation=True, max_length=256, padding=True, return_tensors="pt")
            loss = model(**enc, labels=torch.tensor([label2id[l] for l in y])).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        log.append(round(float(np.mean(losses)), 4))
        print(f"  epoch {ep + 1}: loss {log[-1]:.4f}")
    model.eval()
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return model, tok, {"n_pairs": len(data), "label_counts": dict(counts), "epoch_loss": log,
                        "train_time_sec": round(time.perf_counter() - t0, 1), "epochs": epochs, "lr": lr}


# --------------------------------------------------------------------------- error analysis
NEGATION = {"no", "not", "none", "never", "lack", "lacks", "lacking", "without", "neither", "nor", "absent",
            "fail", "fails", "failed", "unable", "inability", "cannot", "decrease", "decreases", "reduce",
            "reduces", "inhibit", "inhibits", "prevent", "prevents", "suppress", "suppresses"}
NUMERIC = re.compile(r"\d|\b(percent|fold|ratio|proportion|twice|half|higher|lower|more|less|greater)\b", re.I)


def categorize(claim, examined_docs, pred_pairs):
    """One category per wrong claim, checked from most to least objective cause."""
    gold = gold_pairs(claim)
    gdocs = {d for d, _ in gold}
    if gdocs - set(examined_docs):
        return "retrieval_miss"            # a gold abstract never reached the verifier
    if len(gdocs) > 1:
        return "needs_multiple_docs"
    words = set(re.findall(r"[a-z]+", claim["claim"].lower()))
    flipped = {d for d, lab in pred_pairs if d in gdocs and (d, lab) not in gold}
    if flipped and words & NEGATION:
        return "negation"                  # right abstract, polarity got inverted
    if NUMERIC.search(claim["claim"]):
        return "numerical"
    if {d for d, _ in pred_pairs} - gdocs:
        return "entity_mismatch"           # verifier accepted an abstract about a different entity/setting
    if words & NEGATION:
        return "negation"
    return "other"


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-finetune", action="store_true", help="only evaluate the zero-shot NLI model")
    args = ap.parse_args()
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    print("=== Task 5: claim verification ===")
    ensure_dirs()
    set_seed()
    corpus = load_corpus()
    train, val, ev = load_claims("train"), load_claims("val"), load_claims("eval")
    name, ret_scores, val_run, eval_run = best_retriever()
    print(f"retriever: {name} (val nDCG@10 {ret_scores[name]:.4f})")

    variants = {"zero-shot": (AutoModelForSequenceClassification.from_pretrained(NLI_BASE_MODEL).eval(),
                              AutoTokenizer.from_pretrained(NLI_BASE_MODEL), None)}
    if not args.no_finetune:
        # training claims are retrieved with the BM25 settings from Task 1 to pick neutral examples
        from retrieval import BM25, to_run
        p = load_metrics("task1")["best_params"]
        bm25 = BM25([d["full_text"] for d in corpus.values()], stopwords=p["stopwords"]).set_params(p["k1"], p["b"])
        train_run = to_run(bm25.scores([c["claim"] for c in train]), [c["id"] for c in train], list(corpus), k=10)
        variants["fine-tuned"] = finetune_nli(train, corpus, train_run)

    results, scored = {}, {}
    for vname, (model, tok, info) in variants.items():
        t0 = time.perf_counter()
        s = score_claims(val, val_run, corpus, model, tok)
        ms = (time.perf_counter() - t0) / len(val) * 1000
        ts, tc, m = tune(s, val)
        p, r, f = prf1(triples(decide(s, ts, tc, m)), gold_triples(val))
        cv = cross_validated_f1(s, val)
        results[vname] = {"tau_support": ts, "tau_contradict": tc, "max_docs": m,
                          "val_precision": round(p, 4), "val_recall": round(r, 4), "val_f1": round(f, 4),
                          "val_f1_5fold_cv": round(cv[2], 4), "latency_ms_per_claim": round(ms, 1),
                          **({"training": info} if info else {})}
        scored[vname] = s
        print(f"[{vname}] P={p:.4f} R={r:.4f} F1={f:.4f} | 5-fold CV F1={cv[2]:.4f} "
              f"(tau_s={ts}, tau_c={tc}, max_docs={m}) | {ms:.0f} ms/claim")

    chosen = max(results, key=lambda v: results[v]["val_f1_5fold_cv"])
    cfg = results[chosen]
    model, tok, _ = variants[chosen]
    val_preds = decide(scored[chosen], cfg["tau_support"], cfg["tau_contradict"], cfg["max_docs"])
    eval_preds = decide(score_claims(ev, eval_run, corpus, model, tok),
                        cfg["tau_support"], cfg["tau_contradict"], cfg["max_docs"])
    write_csv(PRED_DIR / "t5_val_verification.csv", ["claim_id", "doc_id", "label"],
              [(q, d, lab) for q in sorted(val_preds) for d, lab, _ in val_preds[q]])
    write_csv(PRED_DIR / "t5_verification.csv", ["claim_id", "doc_id", "label"],
              [(q, d, lab) for q in sorted(eval_preds) for d, lab, _ in eval_preds[q]])

    # ------------------------------------------------------------------ error analysis on validation
    errors = []
    for c in val:
        pred = {(d, lab) for d, lab, _ in val_preds[c["id"]]}
        if pred != gold_pairs(c):
            examined = [d for d, _ in val_run[c["id"]][:N_DOCS]]
            errors.append((c["id"], categorize(c, examined, pred)))
    write_csv(PRED_DIR / "t5_val_errors.csv", ["claim_id", "category"], errors)
    counts = Counter(cat for _, cat in errors)
    nei_fp = sum(1 for q, _ in errors if not gold_docs(next(c for c in val if c["id"] == q)))
    print(f"\nchosen: {chosen} | {len(errors)}/{len(val)} validation claims wrong")
    for cat, n in counts.most_common():
        print(f"  {cat:20s} {n:3d}  ({n / len(errors):.1%})")

    save_metrics("task5", {"retriever": name, "retriever_val_ndcg10": ret_scores, "n_docs_examined": N_DOCS,
                           "nli_model": NLI_BASE_MODEL, "chosen_variant": chosen, "variants": results,
                           "errors": {"total": len(errors), "of": len(val), "nei_claims_with_false_positive": nei_fp,
                                      "by_category": dict(counts.most_common())},
                           "eval_labels_emitted": sum(len(v) for v in eval_preds.values())})


if __name__ == "__main__":
    main()

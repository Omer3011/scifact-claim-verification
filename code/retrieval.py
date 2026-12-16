"""Retrieval building blocks shared by all tasks.

* `BM25`        - vectorised Okapi BM25 over a sparse term matrix (scores all docs at once)
* `DenseIndex`  - sentence-transformer bi-encoder with an on-disk embedding cache
* `fuse`        - score interpolation / reciprocal-rank fusion over full score matrices
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Dict, List, Sequence

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from config import CACHE_DIR, DENSE_MAX_SEQ_LEN, TOP_K
from metrics import Run

_TOKEN = re.compile(r"\b\w+\b")


def tokenize(text: str, stopwords: bool = False) -> List[str]:
    toks = _TOKEN.findall(text.lower())
    return [t for t in toks if t not in ENGLISH_STOP_WORDS] if stopwords else toks


# ============================================================================ BM25
class BM25:
    """Okapi BM25 with Lucene-style (always non-negative) IDF.

    Term frequencies are stored once in a CSR matrix; changing k1/b only
    re-weights it, so a full hyper-parameter grid runs in seconds.
    """

    def __init__(self, texts: Sequence[str], stopwords: bool = False):
        self.stopwords = stopwords
        docs = [tokenize(t, stopwords) for t in texts]
        self.vocab: Dict[str, int] = {}
        rows, cols, vals = [], [], []
        for i, toks in enumerate(docs):
            counts: Dict[int, int] = {}
            for t in toks:
                j = self.vocab.setdefault(t, len(self.vocab))
                counts[j] = counts.get(j, 0) + 1
            rows += [i] * len(counts)
            cols += list(counts)
            vals += list(counts.values())
        self.tf = sp.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(self.vocab)), dtype=np.float32)
        self.doc_len = np.asarray(self.tf.sum(axis=1)).ravel()
        df = np.bincount(self.tf.indices, minlength=len(self.vocab))
        n = len(docs)
        self.idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
        self.set_params()

    def set_params(self, k1: float = 1.2, b: float = 0.75) -> "BM25":
        self.k1, self.b = k1, b
        tf = self.tf.tocoo()
        norm = k1 * (1 - b + b * self.doc_len / self.doc_len.mean())
        w = tf.data * (k1 + 1) / (tf.data + norm[tf.row]) * self.idf[tf.col]
        self.weights = sp.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape).tocsc()
        return self

    def query_matrix(self, queries: Sequence[str]) -> sp.csr_matrix:
        rows, cols, vals = [], [], []
        for i, q in enumerate(queries):
            for t in tokenize(q, self.stopwords):
                if t in self.vocab:
                    rows.append(i)
                    cols.append(self.vocab[t])
                    vals.append(1.0)          # repeated query terms count multiple times
        return sp.csr_matrix((vals, (rows, cols)), shape=(len(queries), len(self.vocab)), dtype=np.float32)

    def scores(self, queries: Sequence[str]) -> np.ndarray:
        """(num_queries, num_docs) dense score matrix."""
        return np.asarray((self.query_matrix(queries) @ self.weights.T).todense(), dtype=np.float32)


# ============================================================================ dense
class DenseIndex:
    """Bi-encoder retrieval with cosine similarity over L2-normalised embeddings."""

    def __init__(self, model_name: str, doc_texts: Sequence[str], max_seq_len: int = DENSE_MAX_SEQ_LEN,
                 batch_size: int = 64, cache_tag: str | None = None, model=None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = model if model is not None else SentenceTransformer(model_name, device="cpu")
        self.model.max_seq_length = max_seq_len
        tag = cache_tag or re.sub(r"[^A-Za-z0-9]+", "_", model_name).strip("_")
        self.cache_path = CACHE_DIR / f"corpus_{tag}_{max_seq_len}.npy"
        self.meta_path = self.cache_path.with_suffix(".json")
        self.doc_texts = list(doc_texts)
        self.batch_size = batch_size
        self.emb: np.ndarray | None = None
        self.index_time_sec: float | None = None

    def build(self, use_cache: bool = True) -> "DenseIndex":
        if use_cache and self.cache_path.exists() and self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text())
            if meta.get("n_docs") == len(self.doc_texts):
                self.emb = np.load(self.cache_path)
                # index time is the *measured* time of the run that produced the cache
                self.index_time_sec = meta["index_time_sec"]
                return self
        t0 = time.perf_counter()
        self.emb = self.encode(self.doc_texts, batch_size=self.batch_size, progress=True)
        self.index_time_sec = time.perf_counter() - t0
        if use_cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.save(self.cache_path, self.emb)
            self.meta_path.write_text(json.dumps({
                "model": self.model_name, "n_docs": len(self.doc_texts),
                "index_time_sec": round(self.index_time_sec, 2), "cpu_threads": os.cpu_count()}, indent=2))
        return self

    def encode(self, texts: Sequence[str], batch_size: int = 64, progress: bool = False) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=batch_size, show_progress_bar=progress,
                                 convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)

    def scores(self, queries: Sequence[str]) -> np.ndarray:
        return self.encode(queries, batch_size=64) @ self.emb.T

    def query_latency_ms(self, queries: Sequence[str], k: int = TOP_K) -> float:
        """End-to-end single-query latency: encode one claim, score the corpus, take top-k."""
        self.encode(queries[:2], batch_size=1)                       # warm-up
        t0 = time.perf_counter()
        for q in queries:
            s = self.encode([q], batch_size=1)[0] @ self.emb.T
            top_k_indices(s, k)
        return (time.perf_counter() - t0) / len(queries) * 1000

    def memory_mb(self) -> Dict[str, float]:
        params = sum(p.numel() * p.element_size() for p in self.model.parameters())
        return {"model_mb": round(params / 2**20, 1), "index_mb": round(self.emb.nbytes / 2**20, 1),
                "total_mb": round((params + self.emb.nbytes) / 2**20, 1)}


# ============================================================================ ranking helpers
def top_k_indices(scores: np.ndarray, k: int = TOP_K) -> np.ndarray:
    """Indices of the k highest scores, best first (O(N) partition + O(k log k) sort)."""
    k = min(k, scores.shape[-1])
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.argsort(-scores[part], kind="stable")]


def to_run(score_matrix: np.ndarray, claim_ids: Sequence[int], doc_ids: Sequence[int], k: int = TOP_K) -> Run:
    run = {}
    for row, qid in zip(score_matrix, claim_ids):
        idx = top_k_indices(row, k)
        run[qid] = [(int(doc_ids[i]), float(row[i])) for i in idx]
    return run


# ============================================================================ fusion
def normalize(mat: np.ndarray, how: str) -> np.ndarray:
    if how == "minmax":
        lo, hi = mat.min(1, keepdims=True), mat.max(1, keepdims=True)
        return (mat - lo) / np.maximum(hi - lo, 1e-9)
    if how == "zscore":
        return (mat - mat.mean(1, keepdims=True)) / np.maximum(mat.std(1, keepdims=True), 1e-9)
    raise ValueError(how)


def rrf(mats: Sequence[np.ndarray], k: int = 60) -> np.ndarray:
    out = np.zeros_like(mats[0])
    for m in mats:
        ranks = np.argsort(np.argsort(-m, axis=1), axis=1) + 1
        out += 1.0 / (k + ranks)
    return out


def fuse(bm25: np.ndarray, dense: np.ndarray, method: str, alpha: float = 0.5,
         norm: str = "zscore", rrf_k: int = 60) -> np.ndarray:
    """alpha weights BM25, (1 - alpha) weights the dense retriever."""
    if method == "rrf":
        return rrf([bm25, dense], k=rrf_k)
    return alpha * normalize(bm25, norm) + (1 - alpha) * normalize(dense, norm)

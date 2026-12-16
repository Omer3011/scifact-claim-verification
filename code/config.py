"""Central configuration: paths, model names, seeds and small I/O helpers.

Every script resolves paths relative to the repository root, so the pipeline
can be launched from any working directory.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np

# --------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PRED_DIR = ROOT / "predictions"          # graded submission files only
OUT_DIR = ROOT / "outputs"               # measured metrics, logs, auxiliary runs
METRICS_DIR = OUT_DIR / "metrics"
RUNS_DIR = OUT_DIR / "runs"              # validation runs that are not part of the submission
CACHE_DIR = ROOT / "code" / "cache"      # corpus embeddings + fine-tuned checkpoints

CORPUS_PATH = DATA_DIR / "corpus.jsonl"
TRAIN_PATH = DATA_DIR / "train_claims.jsonl"
VAL_PATH = DATA_DIR / "val_claims.jsonl"
EVAL_PATH = DATA_DIR / "eval_claims.jsonl"

# --------------------------------------------------------------------- experiment settings
SEED = 42
TOP_K = 100                               # documents per claim in every run file

GENERAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"          # 22M params
SCIENTIFIC_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"              # 110M params
DENSE_MAX_SEQ_LEN = 256

# Cross-encoders for Task 3; the one with the best validation nDCG@10 is kept.
# MedCPT (110M, trained on PubMed search logs) is ~5x slower on CPU, so it is opt-in:
#   python code/task3_combine_rerank.py --rerankers cross-encoder/ms-marco-MiniLM-L-6-v2 ncbi/MedCPT-Cross-Encoder
RERANKER_CANDIDATES = ["cross-encoder/ms-marco-MiniLM-L-6-v2"]
RERANK_MAX_LEN = 384          # claim + doc tokens: median doc is ~308 tokens, p90 ~493 (CPU speed trade-off)

NLI_BASE_MODEL = "cross-encoder/nli-deberta-v3-small"             # 142M params


def ensure_dirs() -> None:
    for d in (PRED_DIR, METRICS_DIR, RUNS_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.set_num_threads(min(16, os.cpu_count() or 8))
    except ImportError:  # pragma: no cover
        pass


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj.relative_to(ROOT)) if obj.is_relative_to(ROOT) else str(obj)
    return obj


def save_metrics(name: str, metrics: Dict[str, Any]) -> Path:
    """Persist measured metrics so results.json is assembled from real runs, never typed by hand."""
    ensure_dirs()
    path = METRICS_DIR / f"{name}.json"
    path.write_text(json.dumps(_jsonable(metrics), indent=2), encoding="utf-8")
    return path


def load_metrics(name: str) -> Dict[str, Any]:
    path = METRICS_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run the script that produces '{name}' first.")
    return json.loads(path.read_text(encoding="utf-8"))

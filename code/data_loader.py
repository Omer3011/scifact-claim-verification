"""Loading the SciFact corpus and claim splits."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from config import CORPUS_PATH, EVAL_PATH, TRAIN_PATH, VAL_PATH

SPLIT_PATHS = {"train": TRAIN_PATH, "val": VAL_PATH, "eval": EVAL_PATH}


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(path: Path = CORPUS_PATH) -> Dict[int, Dict[str, Any]]:
    """doc_id -> {title, sentences, full_text}. Insertion order is the corpus order."""
    corpus = {}
    for item in _read_jsonl(path):
        doc_id = int(item["doc_id"])
        sentences = item.get("abstract", [])
        if isinstance(sentences, str):
            sentences = [sentences]
        title = item.get("title", "").strip()
        corpus[doc_id] = {
            "doc_id": doc_id,
            "title": title,
            "sentences": [s.strip() for s in sentences if s.strip()],
            "full_text": f"{title} {' '.join(sentences)}".strip(),
        }
    return corpus


def load_claims(split: str) -> List[Dict[str, Any]]:
    claims = _read_jsonl(SPLIT_PATHS[split])
    for c in claims:
        c["id"] = int(c["id"])
        c.setdefault("evidence", [])
    return claims


def _evidence_items(claim: Dict[str, Any]):
    """Yield (doc_id, label, sentence_ids) for both list- and dict-style evidence."""
    evidence = claim.get("evidence") or []
    if isinstance(evidence, dict):
        for doc_id, annotations in evidence.items():
            for ann in annotations:
                yield int(doc_id), ann["label"].upper(), list(ann.get("sentences", []))
    else:
        for ann in evidence:
            yield int(ann["doc_id"]), ann["label"].upper(), list(ann.get("sentences", []))


def gold_docs(claim: Dict[str, Any]) -> Set[int]:
    return {d for d, _, _ in _evidence_items(claim)}


def gold_pairs(claim: Dict[str, Any]) -> Set[Tuple[int, str]]:
    return {(d, lab) for d, lab, _ in _evidence_items(claim)}


def gold_rationales(claim: Dict[str, Any]) -> List[Tuple[int, str, List[int]]]:
    return list(_evidence_items(claim))


def get_gold_qrels(claims: List[Dict[str, Any]]) -> Dict[int, Set[int]]:
    """claim_id -> set of relevant doc_ids (empty for NOT ENOUGH INFO claims)."""
    return {c["id"]: gold_docs(c) for c in claims}

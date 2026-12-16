# Reproduction guide

All commands run from the repository root. Paths are resolved relative to the repo,
so the scripts also work from any other directory. Seed: `42`. Hardware used: CPU only.

```bash
pip install -r requirements.txt
python code/run_all.py          # Tasks 1-5 + results.json + format check
```

`run_all.py --from N` resumes from task N (earlier outputs must already exist).
Every metric reported in `results.json` / `report.md` is written by the scripts to
`outputs/metrics/task*.json`; `build_results.py` assembles `results.json` from those files.

## Per-task commands

| Task | Command | Writes |
|---|---|---|
| 1 - BM25 | `python code/task1_bm25.py` | `predictions/val_bm25.trec`, `predictions/t1_bm25.trec` |
| 2 - Dense | `python code/task2_dense.py` | `predictions/val_general.trec`, `predictions/t2_general.trec`, `predictions/t2_scientific.trec` |
| 3 - Hybrid + rerank | `python code/task3_combine_rerank.py` | `predictions/t3_hybrid.trec`, `predictions/t3_rerank.trec` |
| 4 - Fine-tuning | `python code/task4_domain_finetune.py` | `predictions/t4_random.trec`, `predictions/t4_hard.trec` |
| 5 - Verification | `python code/task5_verification.py` | `predictions/t5_verification.csv`, `predictions/t5_val_verification.csv`, `predictions/t5_val_errors.csv` |
| results | `python code/build_results.py` | `results.json`, `outputs/ablation.md` |
| check | `python check_format.py .` | - |

Tasks depend on earlier ones: 3 reads the tuned BM25 settings (1) and cached embeddings (2);
4 mines hard negatives with the Task 3 hybrid; 5 picks the retriever with the best validation
nDCG@10 across Tasks 1-4.

Useful options:

* `task3_combine_rerank.py --rerankers cross-encoder/ms-marco-MiniLM-L-6-v2 ncbi/MedCPT-Cross-Encoder`
  also evaluates the biomedical MedCPT reranker (about 5x slower on CPU).
* `task4_domain_finetune.py --base scientific --epochs 3` fine-tunes S-PubMedBERT instead of MiniLM.
* `task5_verification.py --no-finetune` evaluates only the zero-shot NLI model.

## Code layout

| File | Purpose |
|---|---|
| `config.py` | paths, model names, seed, metric persistence |
| `data_loader.py` | corpus / claim loading, gold labels and rationales |
| `metrics.py` | nDCG@10, Recall@100, MRR, P/R/F1, TREC read/write (enforces the submission format) |
| `retrieval.py` | vectorised sparse BM25, cached dense index, score fusion (interpolation / RRF) |
| `task*.py` | one script per task |
| `build_results.py` | builds `results.json` + ablation table from measured metrics |
| `run_all.py` | end-to-end driver |

Caches live in `code/cache/` (corpus embeddings with their measured index time, fine-tuned NLI
checkpoint). Delete the folder to recompute everything from scratch.

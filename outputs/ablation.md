| System | Run | nDCG@10 | Recall@100 | MRR | Latency (ms/query, CPU) |
|---|---|---:|---:|---:|---:|
| BM25 (tuned) | `t1_bm25` | 0.8378 | 0.9906 | 0.8151 | 0.9 |
| Dense - MiniLM-L6 (general) | `t2_general` | 0.8155 | 0.9906 | 0.7993 | 40.9 |
| Dense - S-PubMedBERT (biomedical) | `t2_scientific` | 0.8307 | 0.9906 | 0.8091 | 606.5 |
| Hybrid BM25 + dense | `t3_hybrid` | 0.8741 | 1.0000 | 0.8571 | 607.8 |
| + cross-encoder rerank (top-5) | `t3_rerank` | 0.8676 | 1.0000 | 0.8510 | 1417 |
| Fine-tuned bi-encoder, random negatives | `t4_random` | 0.8395 | 0.9906 | 0.8228 | - |
| Fine-tuned bi-encoder, hard negatives | `t4_hard` | 0.8845 | 0.9906 | 0.8700 | - |

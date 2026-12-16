# Scientific Claim Verification on SciFact

**Evidence retrieval + NLI verification for biomedical claims**: BM25, dense bi-encoders, hybrid fusion, cross-encoder reranking, contrastive fine-tuning with mined hard negatives, and a fine-tuned NLI verifier. All of it runs on CPU, is reproducible with one command, and every reported number is measured and logged by the code.

> Built for the Inter-IIT Tech Meet 15.0 NLP selection bootcamp. Dataset: [SciFact](https://github.com/allenai/scifact) (Wadden et al., EMNLP 2020): 5,183 abstracts, 647 train / 162 validation / 300 test claims.

Given a claim such as *"Metformin reverses lung fibrosis"*, the system finds the abstracts that bear on it, then decides whether each one **SUPPORTS** or **CONTRADICTS** the claim, or returns **NOT ENOUGH INFO**.

```mermaid
flowchart LR
    C[Claim] --> B[BM25<br/>sparse, tuned]
    C --> D[Bi-encoder<br/>PubMedBERT / MiniLM]
    B --> H[Score fusion<br/>min-max, α=0.3]
    D --> H
    H --> R[Cross-encoder<br/>rerank top-k]
    C --> F[Fine-tuned bi-encoder<br/>hard negatives]
    F --> V
    H -.-> F
    V[NLI verifier<br/>DeBERTa-v3, fine-tuned] --> O[SUPPORT / CONTRADICT / NEI]
```

## Results (validation split)

| System | nDCG@10 | Recall@100 | MRR |
|---|---:|---:|---:|
| BM25, tuned (k1=0.9, b=0.45) | 0.838 | 0.991 | 0.815 |
| Dense, all-MiniLM-L6-v2 (general) | 0.816 | 0.991 | 0.799 |
| Dense, S-PubMedBERT-MS-MARCO (biomedical) | 0.831 | 0.991 | 0.809 |
| **Hybrid**, BM25 + PubMedBERT | 0.874 | **1.000** | 0.857 |
| Hybrid + MiniLM cross-encoder rerank (k=5) | 0.868 | 1.000 | 0.851 |
| MiniLM fine-tuned, random in-batch negatives | 0.840 | 0.991 | 0.823 |
| **MiniLM fine-tuned, mined hard negatives** | **0.885** | 0.991 | **0.870** |

| Claim verification (triple-level F1) | Precision | Recall | F1 | 5-fold CV F1 |
|---|---:|---:|---:|---:|
| DeBERTa-v3-small NLI, zero-shot | 0.286 | 0.274 | 0.280 | 0.280 |
| **DeBERTa-v3-small NLI, fine-tuned on train rationales** | **0.608** | **0.524** | **0.563** | **0.502** |

The full ablation, including latency, is regenerated in [`outputs/ablation.md`](outputs/ablation.md); raw metrics, grids and training curves are in [`outputs/metrics/`](outputs/metrics).

## Key findings

1. **Lexical and semantic signals are complementary.** Score fusion beats both of its inputs by 3.6 to 4.3 nDCG points and reaches 100% Recall@100. It adds under 0.4 ms of fusion cost per query. BM25 wins on rare acronyms and gene names (e.g. *"DESMOND"*), while the dense models win on paraphrase (claim *"trans-acting factors such as lncRNAs"* versus abstract *"LincRNA-p21 suppresses translation"*).
2. **Hard negatives matter more than fine-tuning itself.** With random negatives, fine-tuning gains +2.4 nDCG points. With BM25+dense mined hard negatives it gains **+6.9 points**, which turns a 22M-parameter MiniLM into the best retriever and beats a 5x larger biomedical model plus fusion.
3. **An off-the-shelf reranker hurts in this domain.** The MS-MARCO cross-encoder lowers nDCG@10 at every depth (k = 5 to 30) while adding about 0.8 s per query on CPU. Web-search relevance does not transfer to claim/abstract matching. A domain reranker (MedCPT) is supported behind a flag.
4. **The verifier, not the retriever, is the bottleneck.** Fine-tuning NLI on about 3.7k rationale-sentence pairs **doubles F1 (0.28 → 0.56)**. Most of the remaining errors are in reasoning (see the error analysis in [`report.md`](report.md)).

## Methods

- **BM25**: own vectorized implementation (sparse CSR term matrix, Lucene IDF), so a 60-point grid over k1, b and stopwords runs in seconds. Query latency is about 1 ms.
- **Dense retrieval**: sentence-transformers bi-encoders with cosine search over L2-normalized embeddings. Embeddings are cached together with their measured index time.
- **Fusion**: grid over dense model × {min-max, z-score} interpolation × α, plus reciprocal-rank fusion. Fusion runs over *full-corpus* score matrices rather than the union of two top-100 lists.
- **Reranking**: cross-encoder scores are computed once at depth 30 and reused to choose the depth k on validation.
- **Contrastive fine-tuning**: MultipleNegativesRankingLoss in a custom PyTorch loop. Positives from the same claim are masked so they are never used as negatives. Hard negatives are re-sampled each epoch from the top-20 non-gold hits of the Task 3 hybrid. Validation nDCG@10 is tracked per epoch for early stopping and overfitting detection.
- **Verification**: NLI over single sentences and adjacent 2-sentence windows of the top-5 abstracts; abstract-level scores take the max over windows. The NLI model is fine-tuned on gold rationale sentences (entail/contradict) and non-rationale or retrieved-but-irrelevant sentences (neutral). Decision thresholds are tuned on validation, and **5-fold cross-validation over validation claims** gives an unbiased F1 estimate.

All models are open-source encoders with at most 400M parameters, with no generative LLMs, as required by the task rules.

## Reproduce

```bash
pip install -r requirements.txt
python code/run_all.py              # Tasks 1-5, results.json, format check
```

Per-task commands and options are in [`code/README.md`](code/README.md). Timings were measured on a laptop CPU (Ryzen 7 7730U) under concurrent load, so latencies are pessimistic.

## Data

`data/` contains the SciFact corpus and claims (Wadden et al., *Fact or Fiction: Verifying Scientific Claims*, EMNLP 2020), redistributed under the dataset's original [CC BY-NC 2.0](https://github.com/allenai/scifact) license. `check_format.py` is the competition's submission validator.

## Repository layout

```
code/            pipeline (config, data, metrics, retrieval, task1-5, run_all, build_results)
data/            SciFact corpus and claim splits
predictions/     submission files: 9 TREC runs + 3 verification/error CSVs
outputs/         measured metrics (JSON), ablation table, validation runs
results.json     submission summary (generated by code/build_results.py)
report.md        analysis answering Q1-Q5
```

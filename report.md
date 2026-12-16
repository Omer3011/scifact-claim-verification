# Selection Bootcamp – NLP Report

All numbers are validation-split results measured by the code (`outputs/metrics/`).

## Q1. Give two claim IDs where BM25 has higher per-claim nDCG@10 than t2_general, and two where t2_general beats BM25. Explain why.
**BM25 wins: 1156** (1.00 vs 0.00) and **673** (1.00 vs 0.39). Claim 1156 hinges on the rare acronym "DESMOND", which BM25's IDF weights heavily and matches in the gold title. MiniLM has no useful representation for it and retrieves generic weight-loss trials. In 673, the exact term "LDL cholesterol" pins the gold GWAS abstract, while the dense model drifts to broader cardiovascular abstracts.

**General wins: 1311** (1.00 vs 0.00) and **55** (1.00 vs 0.32). These are paraphrase gaps: "trans-acting factors such as lncRNAs" versus "LincRNA-p21", and "AMPK activation" versus "metformin". The evidence shares meaning but few tokens.

## Q2. Which Task 3 component gave the largest validation gain? What did it cost in latency?
**Hybrid fusion** (min-max interpolation, 0.3·BM25 + 0.7·PubMedBERT, over full-corpus scores) raised nDCG@10 from 0.838 (best single system, BM25) to **0.874** (+3.6 points), and Recall@100 to 1.00. The fusion step itself costs 0.4 ms/query. The real cost is running the dense encoder, which raises latency from 0.9 ms (BM25 alone) to 608 ms on our loaded laptop CPU.

The MS-MARCO cross-encoder reranker *lowered* nDCG@10 at every depth tested (best was k=5 at 0.868) while adding 809 ms/query. Its web-search relevance training does not transfer to biomedical claims.

## Q3. Did hard negatives help? Did you see overfitting, and how did you detect it?
**Yes.** Starting from MiniLM (0.816), random in-batch negatives reached 0.840. Hard negatives mined from our BM25+dense hybrid, re-sampled every epoch, reached **0.885** (+6.9 points), the best retriever overall.

We re-encoded the corpus after every epoch and tracked validation nDCG@10 against training loss. For random negatives, epoch 3 cut the loss from 0.067 to 0.047 while validation slipped (0.8395 to 0.8387). That is the onset of overfitting, so early stopping kept epoch 2. The hard-negative run was still improving at epoch 3 (0.864, 0.880, 0.885), so we kept the last epoch.

## Q4. What fraction of your validation verification errors are retrieval_miss?
**8 of 63 errors (12.7%)** are retrieval_miss, meaning a gold abstract was not among the top-5 passed to the verifier. Most errors arise *after* retrieval: numerical/quantifier mismatches (31.7%), entity_mismatch (19.0%), other (14.3%), needs_multiple_docs (12.7%) and negation (9.5%). The verifier, not the retriever, is the bottleneck: fine-tuning it on training rationales cut errors from 109 to 63 and doubled F1 (0.28 to 0.56; 0.50 under 5-fold cross-validated thresholds).

## Q5. What is the single change you would try next, and why?
Replace the NLI verifier with **DeBERTa-v3-base (184M)**, trained with the same rationale fine-tuning recipe. Over 85% of the remaining errors happen after retrieval, and the largest group is numerical/quantifier reasoning ("reduces by 30%", "most participants"). Smaller NLI models handle this poorly, and model capacity is known to help. The fine-tuning recipe already doubled F1 at small scale, so a larger verifier is the most direct lever. It stays within the 400M-parameter limit and needs no change to the retrieval stack.

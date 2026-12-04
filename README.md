# CheckThat! 2025 Subtask 4b: Scientific Claim Source Retrieval

### Upfront GenAI Usage Disclosure

AI was used only to assist with code debugging, particularly in structuring and modularizing the code, scheduling tasks, and cross-checking our work.
All experiments, ideation, pipeline design, architectural decisions at every stage, and resource allocation were independently carried out by our team.

All experiments, ideation, pipeline design, architectural decisions at every stage, and resource allocation were independently carried out by our team.

A multi-stage hybrid retrieval, domain-adapted neural reranking, and GroupKFold stacking system for **CLEF CheckThat! 2025 Subtask 4b (Scientific Claim Source Retrieval)** — built strictly with open-source local and Kaggle models (no external LLM APIs) and strict zero test-set leakage.

| Split | Model | MRR@1 | MRR@5 (Official) | R@5 |
|-------|-------|------:|-----------------:|----:|
| **Dev** (`N=1,400`, 5-fold GroupKFold OOF) | `final_stack_logreg_meta` | 0.7829 | **0.8245** | 0.8829 |
| **Test** (`N=1,446`, single frozen eval) | `final_stack_logreg_meta` | 0.7185 | **0.7618** | 0.8320 |
| *Test Baseline* | `lex_bm25_raw` | 0.4308 | 0.4859 | — |

---

## 1. Introduction

Social media posts frequently cite findings from scientific studies without linking to the source publication, making automated fact-checking and claim provenance verification difficult. Given a short, noisy tweet implicitly referencing a scientific paper, **CheckThat! 2025 Subtask 4b** requires retrieving and ranking the top-5 candidate papers (`cord_uid`) from a fixed CORD-19 corpus of **7,718** research articles (`subtask4b_collection_data.pkl`). The official evaluation metric is **Mean Reciprocal Rank at 5 (`MRR@5`)**.

Key structural properties and constraints discovered during exploratory analysis shaped our design:
1. **Strict Zero-Overlap Corpus Split:** `train` contains 12,853 tweets referencing 6,946 unique papers, while `dev` contains 1,400 tweets referencing 772 unique papers (`6,946 + 772 = 7,718`). Every dev target paper is completely unseen during training, meaning naive negative sampling or multi-epoch overfitting easily memorizes training papers instead of generalizing to unseen papers.
2. **Short Query vs. Rich Metadata:** Tweets average ~29 words, often mixing lay paraphrases, numerical statistics, author surnames, journal names, or publication years (`title` and `abstract` have 0 nulls, while `authors` and `journal` provide high-precision exact cues).
3. **No External LLM APIs & Tight Hardware Constraints:** All models run strictly on open weights across our local **RTX 5070 Laptop GPU (8 GB VRAM, BF16)** and **Kaggle T4x2** notebooks (`kaggle/`), evaluated on `subtask4b_query_tweets_test_gold.tsv` only after all weights and hyperparameters were frozen.

---

## 2. Method

We built a **retrieve → fuse → rerank → meta-stack** architecture designed to combine lexical precision and deep semantic matching across diverse open-source model families:

```
                 Query Tweet (cleaned URLs / @handles / hashtags)
                                       │
       ┌───────────────────────────────┴───────────────────────────────┐
       ▼                                                               ▼
  [Stage 1A: Lexical Suite]                               [Stage 1B: Dense Bi-Encoders]
  • lex_bm25_raw (bm25s Robertson)                        • Qwen/Qwen3-Embedding-8B (Kaggle T4x2)
  • lex_bm25_bio (biomedical tokenization)                • Qwen/Qwen3-Embedding-4B (Kaggle T4x2)
  • lex_bm25f_meta (Title+Abs+Meta Lucene BM25)           • Qwen/Qwen3-Embedding-0.6B (Local)
  • lex_tfidf_wc (Word 1-2g + Char_WB 3-5g cosine)        • BAAI/bge-m3 (Local)
  • lex_hybrid (min-max lexical blend)                    • BAAI/bge-large-en-v1.5 (BF16 LoRA FT)
       └───────────────────────────────┬───────────────────────────────┘
                                       ▼
                [Stage 2: Stage-1 Convex Fusion Pools]
                • pool_local_v0 (4 local models -> Dev R@50=0.9179)
                • pool_stage1   (6 models w/ Qwen3-4B -> Dev R@60=0.9521)
                • pool_stage1_v2 (7 models w/ Qwen3-8B -> Dev R@60=0.9507, R@100=0.9621)
                                       │
                                       ▼
                [Stage 3: Second-Stage Neural Cross-Encoders]
                • BAAI/bge-reranker-v2-m3 (Zero-Shot, over pool_local_v0@50)
                • BAAI/bge-reranker-v2-m3 (BF16 LoRA Listwise FT, over pool_stage1@60)
                • microsoft/deberta-v3-large (BF16 LoRA Listwise FT, over pool_stage1_v2@50)
                                       │
                                       ▼
                [Stage 4: 5-Fold GroupKFold OOF L2 Logistic Meta-Ranker (`final_stack`)]
                47 features over pool_stage1_v2@60:
                10 models × (z, min-max, max-margin, recip-rank) + 7 metadata overlap features
                                       │
                                       ▼
                      Top-5 Ranked `cord_uid` Predictions
```

### Key Methodological Details
- **Rich Document Serialization & Lexical Retrieval (`src/utils.py`, `src/lexical.py`):** Each paper is serialized in `rich` format (`Title`, `Authors`, `Journal`, `Year`, `Abstract`). `lex_bm25_raw` runs lowercase whitespace `bm25s` (Robertson variant, `k1=1.5, b=0.75`). Biomedical tokenization preserves hyphenated/alphanumeric terms (`covid-19`, `sars-cov-2`, `il-6`), and `lex_bm25f_meta` combines Lucene BM25 field scores as `1.6 * title + 1.0 * abstract + 0.35 * metadata + 0.6 * title_abstract`. `lex_tfidf_wc` computes `0.65 * Word(1-2g) + 0.35 * Char_WB(3-5g)` sublinear TF-IDF cosine similarity.
- **SOTA Open Dense Bi-Encoders + Leakage-Free Fine-Tuning (`src/dense.py`, `src/train_biencoder.py`):**
  - Off-the-shelf instruction-aware bi-encoders (`Qwen/Qwen3-Embedding-8B` and `Qwen3-Embedding-4B` on Kaggle T4x2 FP16; `Qwen3-Embedding-0.6B` and `BAAI/bge-m3` locally) are paired with a locally fine-tuned `BAAI/bge-large-en-v1.5` (`dense_bge_large_ft`, BF16 LoRA `r=32`).
  - Hard negatives for contrastive training (`MultipleNegativesRankingLoss`) are mined from `dense_qwen3_06b_zs` and `lex_hybrid` **strictly restricted to the 6,946 training papers** (`train_doc_set`), completely excluding the 772 dev papers.
- **Stage-1 Multi-Family Convex Fusion (`src/fusion.py`):** Optimizing per-query min-max convex weights on dev fuses sparse precision (`lex_bm25f_meta`, `lex_tfidf_wc`) with complementary dense representations (`dense_qwen3_8b_zs`, `dense_qwen3_4b_zs`, `dense_qwen3_06b_zs`, `dense_bge_m3_zs`, `dense_bge_large_ft`), reaching `R@60=0.9507` (`1,331/1,400`) and `R@100=0.9621` on dev in `pool_stage1_v2`.
- **BF16 LoRA Listwise InfoNCE Cross-Encoders (`src/train_reranker.py`):**
  - Both `BAAI/bge-reranker-v2-m3` (`G=6` candidates/query, `r=32`, evaluated over `pool_stage1@60`) and `microsoft/deberta-v3-large` (`G=4` candidates/query, `r=32`, evaluated over `pool_stage1_v2@50`) are fine-tuned for 1 epoch on train-only hard negatives mined from `dense_qwen3_4b_zs`, `dense_qwen3_06b_zs`, and `lex_hybrid`.
  - Listwise InfoNCE directly optimizes the softmax log-likelihood of the positive paper over hard negatives. Note that `rerank_bge_m3_zs_v0` (`0.6125` test) and `rerank_bge_m3_ft` (`0.6830` test) reranked different candidate pools (`pool_local_v0@50` vs. `pool_stage1@60`), so their raw difference reflects both the stronger pool (`0.6141 -> 0.6812` test) and fine-tuning. In a controlled comparison on the final pool `pool_stage1_v2@50`, `rerank_deberta_large_ft` provides a direct gain from `0.7621 -> 0.8048` on dev and `0.6869 -> 0.7275` on test.
- **5-Fold GroupKFold Stacking (`src/stacking.py`):** Grouped by `cord_uid` so no paper's tweets cross fold boundaries, 5 meta-rankers are compared strictly out-of-fold over 47 engineered features (`z-score`, `min-max`, `margin from query max`, and `1/(rank+1)` for all 10 diverse models, plus `title_jacc`, `title_rec`, `abs_rec`, `num_rec`, `journal_hit`, `author_hit`, `year_hit`). Unscaled L2 Logistic Meta-Ranker (`logreg_meta`) achieved the highest OOF `MRR@5` (**0.8245**) and was selected automatically.

---

## 3. Results

All `dev` numbers (`N=1,400`) and frozen `test` numbers (`N=1,446`) below are verified directly from committed files in `predictions/` (`predictions/dev_<exp_id>.tsv` and `predictions/test_<exp_id>.tsv`, or `predictions/test_predictions.tsv` for `final_stack`) using `evaluate_4b.py`:

### Main Progression & Ablation Table

| System / Exp ID | Stage | Dev MRR@1 | Dev MRR@5 | Dev R@5 | Test MRR@1 | Test MRR@5 |
|---|---|---:|---:|---:|---:|---:|
| `lex_bm25_raw` (`bm25s` Robertson) | Lexical | 0.5393 | 0.5925 | 0.6721 | 0.4308 | 0.4859 |
| `lex_bm25_bio` (Bio tokenization) | Lexical | 0.5871 | 0.6372 | 0.7150 | 0.4765 | 0.5322 |
| `lex_bm25f_meta` (Field-weighted BM25F) | Lexical | 0.5700 | 0.6238 | 0.7114 | 0.4827 | 0.5357 |
| `lex_tfidf_wc` (Word + Char TF-IDF) | Lexical | 0.5950 | 0.6455 | 0.7207 | 0.4779 | 0.5383 |
| `lex_hybrid` (Hybrid lexical fusion) | Lexical | 0.6007 | 0.6535 | 0.7336 | 0.5055 | 0.5615 |
| `dense_bge_m3_zs` | Dense (ZS) | 0.5450 | 0.6074 | 0.7093 | 0.4585 | 0.5208 |
| `dense_bge_large_zs` | Dense (ZS) | 0.5550 | 0.6142 | 0.7029 | 0.4564 | 0.5234 |
| `dense_qwen3_06b_zs` | Dense (ZS) | 0.6043 | 0.6626 | 0.7593 | 0.4910 | 0.5610 |
| `dense_bge_large_ft` (BF16 LoRA FT) | Dense (FT) | 0.6421 | 0.6948 | 0.7721 | 0.5539 | 0.6191 |
| `dense_qwen3_4b_zs` (Kaggle T4x2) | Dense (ZS) | 0.6500 | 0.7109 | 0.8071 | 0.5533 | 0.6234 |
| `dense_qwen3_8b_zs` (Kaggle T4x2) | Dense (ZS) | 0.6557 | 0.7180 | 0.8093 | 0.5705 | 0.6402 |
| `pool_local_v0` (4 local Stage-1 models) | Stage-1 Fusion | 0.6557 | 0.7119 | 0.7971 | 0.5498 | 0.6141 |
| `pool_stage1` (6 models w/ Qwen3-4B) | Stage-1 Fusion | 0.7057 | 0.7600 | 0.8421 | 0.6141 | 0.6812 |
| `pool_stage1_v2` (7 models w/ Qwen3-8B) | Stage-1 Fusion | 0.7086 | 0.7621 | 0.8400 | 0.6210 | 0.6869 |
| `rerank_bge_m3_zs_v0` (Zero-Shot, over `pool_local_v0@50`) | Rerank (ZS) | 0.6429 | 0.6999 | 0.7857 | 0.5539 | 0.6125 |
| `rerank_bge_m3_ft` (LoRA Listwise, over `pool_stage1@60`) | Rerank (FT) | 0.7057 | 0.7494 | 0.8171 | 0.6328 | 0.6830 |
| `rerank_deberta_large_ft` (LoRA Listwise, over `pool_stage1_v2@50`) | Rerank (FT) | 0.7607 | 0.8048 | 0.8743 | 0.6757 | 0.7275 |
| `stack_mid` (9 models pre-DeBERTa) | Meta-Stack OOF | 0.7371 | 0.7858 | 0.8571 | 0.6694 | 0.7254 |
| **`final_stack_logreg_meta` (Final 10-Model System)** | **Meta-Stack** | **0.7829** | **0.8245** | **0.8829** | **0.7185** | **0.7618** |

### Stacker Comparison on Dev (5-Fold GroupKFold OOF, 10 Models over `pool_stage1_v2@60`)

| Stacker Variant | Dev OOF MRR@1 | Dev OOF MRR@5 | Dev OOF R@5 |
|---|---:|---:|---:|
| Method A: Convex Z-Score Blend (`deberta_ft` weight `0.4365`) | 0.7764 | 0.8196 | 0.8814 |
| **Method B1: Unscaled L2 Logistic Meta-Ranker (+metadata)** | **0.7829** | **0.8245** | **0.8829** |
| Method B2: Scaled L2 Logistic Meta-Ranker (+metadata) | 0.7807 | 0.8228 | 0.8836 |
| Method C: LightGBM LambdaRank (+metadata) | 0.7786 | 0.8202 | 0.8793 |
| Method D: 50/50 Z-Blend (Logistic + LambdaRank) | 0.7814 | 0.8228 | 0.8807 |

### Dev Error Analysis (`final_stack_logreg_meta`, `N=1,400`)
- **Hits:** `Hit@1 = 1,096` (78.29%), `Hit@5 = 1,236` (88.29%), leaving 164 queries where the gold paper was ranked >5.
- **Stage-1 vs. Stage-2 Error Decomposition:** `pool_stage1_v2@60` covers `1,331 / 1,400` (`R@60 = 0.9507`), so **69 errors (42.1%)** are Stage-1 candidate misses (gold outside top-60), while **95 errors (57.9%)** are Stage-2/Stacker ranking misses inside the top-60 pool.
- **Query Length Sensitivity:** Shorter tweets (`<= 15` words, `n=144`) have a lower Hit@5 rate (**0.8472**) than longer descriptive tweets (`> 15` words, `n=1,256`, Hit@5 = **0.8869**), reflecting sparser topical signal when tweets are brief or vague.

---

## 4. Discussion

Our final pipeline directly illustrates several foundational principles of Information Retrieval:
1. **Inverted Indexes, Term Weighting & Domain Tokenization (BM25 / BM25F / TF-IDF):** Replacing raw whitespace splitting (`lex_bm25_raw`, test MRR@5 `0.4859`) with biomedical tokenization (`lex_bm25_bio`, `0.5322`), structured multi-field weighting (`lex_bm25f_meta`, `0.5357`), and word+character n-gram TF-IDF (`lex_tfidf_wc`, `0.5383` — handling morphological variants, typos, and hashtags like `#SARSCoV2`) lifts sparse retrieval to `0.5615` (`lex_hybrid`).
2. **Mitigating the Vocabulary / Lexical-Semantic Gap:** Tweets frequently paraphrase scientific claims in colloquial language (e.g., *"blood thinners help hospitalized patients"* vs. *"therapeutic anticoagulation"*). Instruction-tuned dense bi-encoders (`Qwen3-Embedding-8B`, test MRR@5 `0.6402`) map semantically equivalent expressions into a shared metric space, outperforming `lex_hybrid` by `+0.0787` MRR@5.
3. **Multi-Stage Retrieve-and-Rerank Architecture:** Computing full token-to-token cross-attention between 1,446 queries and 7,718 documents would require >11M forward passes. Restricting expensive cross-encoders to a high-recall hybrid Stage-1 pool (`pool_stage1_v2@60`, dev `R@60=0.9507`) balances sub-second Stage-1 filtering with deep Stage-2 interaction.
4. **Score Normalization, Query-Dependent Calibration & Hybrid Fusion:** Sparse BM25 scores, cosine similarities, and cross-encoder logits live on incomparable scales and vary in dynamic range across queries. Per-query `z`-normalization, min-max scaling, margin-from-max, and rank-reciprocal features allow heterogeneous retrievers to fuse cleanly (`pool_stage1_v2` jumps `+0.0467` test MRR@5 over the best single Stage-1 model `dense_qwen3_8b_zs`).
5. **Cross-Attention vs. Bi-Encoder Representation & Listwise Learning-to-Rank:** Fine-tuning cross-encoders via **Listwise InfoNCE** over **strictly train-only mined hard negatives** models fine-grained numeric, entity, and negation alignment across tweet and abstract, pushing `rerank_deberta_large_ft` to `0.7275` solo test MRR@5 — and stacking 10 diverse lexical, dense, cross-encoder, and metadata signals pushes the final system to **`0.7618` test MRR@5**.
6. **Standalone Rerankers vs. Ensembling & Dev-to-Test Shift:** Solo `bge-reranker-v2-m3` models actually trail the multi-model Stage-1 fusion pools they rerank (`rerank_bge_m3_zs_v0`: `0.6999` vs `0.7119` dev; `rerank_bge_m3_ft`: `0.7494` vs `0.7600` dev, `0.6830` vs `0.6812` test), because fusion pools already aggregate 4–6 diverse retrievers whereas a single reranker scores each candidate pair independently without prior fusion priors. However, inside the meta-stacker (`stack_mid`, `final_stack`), `rerank_bge_m3_ft` supplies crucial complementary cross-attention signal (receiving the second-highest convex weight `0.1132` after `deberta-v3-large` at `0.4365`). Across every stage, `test` sits `~0.06–0.11` MRR@5 below `dev` due to distribution shift across unseen test tweets/papers, while the major architectural jumps (lexical -> dense FT/8B -> Stage-1 fusion -> DeBERTa-FT -> 10-model stacking) transfer directly to test.

---

## 5. How to Run

### Setup

**macOS / Linux (bash):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### Fast Reproduction from Committed Score Caches (CPU, <30s)
All 22 required `dev`/`test` `.npz` model score caches (~24 MB total) are committed in `experiments/cache/`. Running `reproduce_from_cache` re-runs the 5-fold GroupKFold meta-ranker from scratch on CPU, regenerates `predictions/dev_final_stack.tsv` and `predictions/test_predictions.tsv`, and verifies exact scores:

```bash
# macOS / Linux (bash)
python -m src.pipeline --mode reproduce_from_cache
python -m src.pipeline --mode reproduce_from_cache --eval_test
```
```powershell
# Windows (PowerShell)
python -m src.pipeline --mode reproduce_from_cache
python -m src.pipeline --mode reproduce_from_cache --eval_test
```

### Full End-to-End Reproduction (Local 8 GB+ CUDA GPU + Kaggle T4x2)
Two Stage-1 dense models (`Qwen/Qwen3-Embedding-4B` and `Qwen/Qwen3-Embedding-8B`) exceed 8 GB VRAM and were extracted on **Kaggle T4x2** notebooks (`kaggle/exp1_qwen3_emb4b` and `kaggle/exp3_sota_emb8b_inf7b`). To reproduce the complete 10-model system from raw data:

1. **Extract Kaggle 4B/8B embeddings into `experiments/cache/`** (requires Kaggle API credentials in `~/.kaggle/kaggle.json` and the `data/` files uploaded as private dataset `checkthat2025-4b-data`):
   ```bash
   # Push and download outputs once each Kaggle kernel completes:
   kaggle kernels push -p kaggle/exp1_qwen3_emb4b
   kaggle kernels push -p kaggle/exp3_sota_emb8b_inf7b
   kaggle kernels output choudharymanas/checkthat-2025-4b-qwen3-embedding-4b -p experiments/cache
   kaggle kernels output choudharymanas/checkthat-2025-4b-sota-emb8b-inf7b -p experiments/cache
   ```
   *(If `dense_qwen3_4b_zs` and `dense_qwen3_8b_zs` caches are not present, `full_local` still runs end-to-end using the local retrievers and rerankers, producing lower scores.)*

2. **Run full local training, fusion, reranking, and stacking:**
   ```bash
   python -m src.pipeline --mode full_local --eval_test
   ```

### Verifying Any Row with the Official Scorer
Every row in the Results table has corresponding committed TSVs in `predictions/` and can be checked directly:
```bash
python evaluate_4b.py --gold data/subtask4b_query_tweets_dev.tsv --pred predictions/dev_final_stack.tsv
python evaluate_4b.py --gold data/subtask4b_query_tweets_test_gold.tsv --pred predictions/test_predictions.tsv
# Example ablation check (replace <exp_id> with any row from Section 3):
python evaluate_4b.py --gold data/subtask4b_query_tweets_test_gold.tsv --pred predictions/test_rerank_deberta_large_ft.tsv
```

---

## 6. Team

| Name | Roll Number | Contribution |
|---|---|---|
| Manas Choudhary | 24AI10036 | System architecture, Kaggle 4B/8B dense retrieval, LoRA Listwise reranking (`deberta-v3-large`, `bge-reranker-v2-m3`) & GroupKFold stacking |
| Yashit Verma | 24AI10050 | Dense bi-encoders (`Qwen3-Embedding-0.6B`, `BGE-M3`, `BGE-large`), train-only hard-negative mining, LoRA fine-tuning & Stage-1 convex fusion |
| Parth Asati | 24AI10042 | Lexical retrieval suite (`BM25-Bio`, `BM25F`, word+char TF-IDF, `lex_hybrid`), metadata serialization & zero-shot cross-encoder reranking |
| Rohit Mehtre | 24AI10045 | LightGBM LambdaRank ablation, metadata overlap features (`title_jacc`, `num_rec`, `author_hit`), score normalization, dev error analysis & `README.md` |

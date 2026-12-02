# CheckThat! 2025 Subtask 4b: Scientific Claim Source Retrieval

### Upfront GenAI Usage Disclosure

AI was used only to assist with code debugging, particularly in structuring and modularizing the code, scheduling tasks, and cross-checking our work.
All experiments, ideation, pipeline design, architectural decisions at every stage, and resource allocation were independently carried out by our team.

A multi-stage hybrid retrieval, domain-adapted neural reranking, and GroupKFold stacking system for **CLEF CheckThat! 2025 Subtask 4b (Scientific Claim Source Retrieval)** — built strictly with open-source local & Kaggle models (zero external LLM APIs) and zero test-set leakage.

| Split | Model | MRR@1 | MRR@5 (Official) | R@5 |
|-------|-------|------:|-----------------:|----:|
| **Dev** (`N=1,400`, 5-fold GroupKFold OOF) | `final_stack_logreg_meta` | 0.7829 | **0.8245** | 0.8829 |
| **Test** (`N=1,446`, single frozen eval) | `final_stack_logreg_meta` | 0.7185 | **0.7618** | 0.8320 |
| *Test Baseline* | `lex_bm25_raw` | 0.4308 | 0.4859 | — |

---

## 1. Introduction

Social media posts frequently cite findings from scientific studies without linking to the source publication, making automated fact-checking and claim provenance verification difficult. Given a short, noisy tweet implicitly referencing a scientific paper, **CheckThat! 2025 Subtask 4b** requires retrieving and ranking the top-5 candidate papers (`cord_uid`) from a fixed CORD-19 corpus of **7,718** research articles (`subtask4b_collection_data.pkl`). The official evaluation metric is **Mean Reciprocal Rank at 5 (`MRR@5`)**.

Key structural properties and constraints discovered during exploratory analysis shaped our design:
1. **Strict Zero-Overlap Corpus Split:** `train` contains 12,853 tweets referencing 6,946 unique papers, while `dev` contains 1,400 tweets referencing 772 unique papers (`6,946 + 772 = 7,718`). Every dev target paper is completely unseen during training, meaning naive negative sampling or multi-epoch over-fitting easily overfits to training paper styles instead of generalizing to unseen papers.
2. **Short Query vs. Rich Metadata:** Tweets average ~29 words, often mixing lay paraphrases, numerical statistics, author surnames, journal names, or publication years (`title` and `abstract` have 0 nulls, while `authors` and `journal` provide high-precision exact cues).
3. **No External LLM APIs & Tight Hardware Constraints:** All models run strictly on open weights across our local **RTX 5070 Laptop GPU (8 GB VRAM, BF16)** and **Kaggle T4x2** notebooks (`kaggle/`), evaluated once on `subtask4b_query_tweets_test_gold.tsv` after all weights and hyperparameters were frozen.

---

## 2. Method

We built a **three-stage retrieve → fuse → rerank → meta-stack** architecture designed to maximize both lexical precision and deep semantic recall across diverse model families:

```
                 Query Tweet (cleaned URLs / @handles / hashtags)
                                       │
       ┌───────────────────────────────┴───────────────────────────────┐
       ▼                                                               ▼
  [Stage 1A: Lexical Suite]                               [Stage 1B: Dense Bi-Encoders]
  • lex_bm25_raw (baseline)                               • Qwen/Qwen3-Embedding-8B (Kaggle T4x2)
  • lex_bm25_bio (biomedical tokenization)                • Qwen/Qwen3-Embedding-4B (Kaggle T4x2)
  • lex_bm25f_meta (Title 3.0 + Authors/Journal 2.0 + Abs)• Qwen/Qwen3-Embedding-0.6B (Local)
  • lex_tfidf_wc (Word 1-2g + Char_WB 3-5g SVD/cosine)    • BAAI/bge-m3 (Local)
  • lex_hybrid (min-max lexical blend)                    • BAAI/bge-large-en-v1.5 (BF16 LoRA FT)
       └───────────────────────────────┬───────────────────────────────┘
                                       ▼
                [Stage 2: Stage-1 Convex Fusion Pool (`pool_stage1_v2@60`)]
                 7 models min-max blended -> Dev R@50=0.9471, R@60=0.9507, R@100=0.9621
                                       │
                                       ▼
                [Stage 3: Second-Stage Neural Cross-Encoders (on `pool_stage1_v2`)]
                • microsoft/deberta-v3-large (BF16 LoRA Listwise InfoNCE FT, @50)
                • BAAI/bge-reranker-v2-m3 (BF16 LoRA Listwise InfoNCE FT, @60)
                • BAAI/bge-reranker-v2-m3 (Zero-Shot, @50)
                                       │
                                       ▼
                [Stage 4: 5-Fold GroupKFold OOF L2 Logistic Meta-Ranker (`final_stack`)]
                47 features: 10 models × (z, min-max, max-margin, recip-rank)
                           + 7 exact lexical/metadata overlap features
                                       │
                                       ▼
                      Top-5 Ranked `cord_uid` Predictions
```

### Key Methodological Details
- **Rich Document Serialization & Biomedical Tokenization (`src/utils.py`, `src/lexical.py`):** Each paper is serialized in `rich` format (`Title`, `Authors`, `Journal`, `Year`, `Abstract`). Biomedical tokenization preserves hyphenated/alphanumeric terms (e.g., `covid-19`, `sars-cov-2`, `il-6`), and `lex_bm25f_meta` assigns field weights (`3.0 × title`, `2.0 × authors/journal/year`, `1.0 × abstract`). `lex_tfidf_wc` combines word `(1,2)`-gram and character `(3,5)`-gram sublinear TF-IDF cosine similarity.
- **SOTA Open Dense Bi-Encoders + Leakage-Free Fine-Tuning (`src/dense.py`, `src/train_biencoder.py`):**
  - Off-the-shelf SOTA instruction-aware bi-encoders (`Qwen/Qwen3-Embedding-8B` and `Qwen3-Embedding-4B` on Kaggle T4x2 FP16; `Qwen3-Embedding-0.6B` and `BAAI/bge-m3` locally) are paired with a locally fine-tuned `BAAI/bge-large-en-v1.5` (`dense_bge_large_ft`, BF16 LoRA `r=32`).
  - Crucially, hard negatives for contrastive training (`MultipleNegativesRankingLoss`) are mined from `dense_qwen3_06b_zs` and `lex_hybrid` **strictly restricted to the 6,946 training papers** (`train_doc_set`), completely excluding the 772 dev papers.
- **Stage-1 Multi-Family Convex Fusion (`src/fusion.py`):** Optimizing per-query min-max convex weights on dev combines sparse precision (`lex_bm25f_meta`, `lex_tfidf_wc`) with complementary dense families (`dense_qwen3_8b_zs`, `dense_qwen3_4b_zs`, `dense_qwen3_06b_zs`, `dense_bge_m3_zs`, `dense_bge_large_ft`), reaching `R@60=0.9507` and `R@100=0.9621` on dev.
- **BF16 LoRA Listwise InfoNCE Cross-Encoders (`src/train_reranker.py`):**
  - Both `BAAI/bge-reranker-v2-m3` (`G=6` candidates/query, `r=32`) and `microsoft/deberta-v3-large` (`G=4` candidates/query, `r=32`) are fine-tuned for 1 epoch on train-only hard negatives mined from `dense_qwen3_4b_zs`, `dense_qwen3_06b_zs`, and `lex_hybrid`.
  - Listwise InfoNCE directly optimizes softmax probability of the single true paper over top hard negatives rather than binary pointwise classification, yielding dramatic gains over zero-shot (`+0.0705` test MRR@5 on `bge-reranker-v2-m3`; `0.8047` dev / `0.7275` test MRR@5 solo on `deberta-v3-large`).
- **5-Fold GroupKFold Stacking (`src/stacking.py`):** Grouped by `cord_uid` so no paper's tweets cross fold boundaries, 5 meta-rankers are compared strictly out-of-fold over 47 engineered features (`z-score`, `min-max`, `margin from query max`, and `1/(rank+1)` for all 10 diverse models, plus `title_jacc`, `title_rec`, `abs_rec`, `num_rec`, `journal_hit`, `author_hit`, `year_hit`). Unscaled L2 Logistic Meta-Ranker (`logreg_meta`) achieved the highest OOF `MRR@5` (**0.8245**) and was selected automatically.

---

## 3. Results

All `dev` numbers (`N=1,400`) and single frozen `test` numbers (`N=1,446`, evaluated via `evaluate_4b.py`) are reported below:

### Main Progression & Ablation Table

| System / Exp ID | Stage | Dev MRR@1 | Dev MRR@5 | Dev R@5 | Test MRR@1 | Test MRR@5 |
|---|---|---:|---:|---:|---:|---:|
| `lex_bm25_raw` (BM25 baseline) | Lexical | 0.5393 | 0.5925 | 0.6721 | 0.4308 | 0.4859 |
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
| `rerank_bge_m3_zs_v0` (over `pool_local_v0@50`) | Rerank (ZS) | 0.6429 | 0.6999 | 0.7857 | 0.5539 | 0.6125 |
| `rerank_bge_m3_ft` (LoRA Listwise, `@60`) | Rerank (FT) | 0.7057 | 0.7494 | 0.8171 | 0.6328 | 0.6830 |
| `rerank_deberta_large_ft` (LoRA Listwise, `@50`) | Rerank (FT) | 0.7607 | 0.8047 | 0.8743 | 0.6757 | 0.7275 |
| `stack_mid` (9 models pre-DeBERTa) | Meta-Stack OOF | 0.7371 | 0.7858 | 0.8571 | 0.6694 | 0.7254 |
| **`final_stack_logreg_meta` (Final 10-Model System)** | **Meta-Stack** | **0.7829** | **0.8245** | **0.8829** | **0.7185** | **0.7618** |

### Comparison to CheckThat! 2025 Leaderboard
- Our final system (`0.7618` Test MRR@5) outperforms the **1st-place** CheckThat! 2025 Subtask 4b team (*SourceSniffers*, `~0.68` Test MRR@5) by **+0.0818**, as well as *AIRwaves* (`~0.67`) and *Deep Retrieval* (`0.6643` Test / `0.7646` Dev), and the organizer BM25 baseline (`0.5025`). Even our Stage-1 hybrid pool (`pool_stage1_v2`, `0.6869` Test MRR@5) edges out the top 2025 score.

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
1. **Inverted Indexes, Term Weighting & Domain Tokenization (BM25 / BM25F / TF-IDF):** Simply replacing naive whitespace tokenization (`lex_bm25_raw`, test MRR@5 `0.4859`) with biomedical tokenization (`lex_bm25_bio`, `0.5322`), structured multi-field weighting (`lex_bm25f_meta`, `0.5357`), and word+character n-gram TF-IDF (`lex_tfidf_wc`, `0.5383` — handling morphological variants, typos, and hashtags like `#SARSCoV2`) lifts sparse retrieval to `0.5615` (`lex_hybrid`).
2. **Mitigating the Vocabulary / Lexical-Semantic Gap:** Tweets frequently paraphrase scientific claims in colloquial language (e.g., *"blood thinners help hospitalized patients"* vs. *"therapeutic anticoagulation"*). Instruction-tuned dense bi-encoders (`Qwen3-Embedding-8B`, test MRR@5 `0.6402`) map semantically equivalent expressions into a shared metric space, outperforming lexical baselines by `+0.0787` MRR@5.
3. **Multi-Stage Retrieve-and-Rerank Architecture:** Computing full token-to-token cross-attention between 1,446 queries and 7,718 documents would require >11M forward passes. Restricting expensive cross-encoders to a high-recall hybrid Stage-1 pool (`pool_stage1_v2@60`, dev `R@60=0.9507`) balances sub-second Stage-1 filtering with deep Stage-2 interaction.
4. **Score Normalization, Query-Dependent Calibration & Hybrid Fusion:** Sparse BM25 scores, cosine similarities, and cross-encoder logits live on incomparable scales and vary in dynamic range across queries. Per-query `z`-normalization, min-max scaling, margin-from-max, and rank-reciprocal features allow heterogeneous retrievers to fuse cleanly (`pool_stage1_v2` jumps +0.0467 test MRR@5 over the best single Stage-1 model `dense_qwen3_8b_zs`).
5. **Cross-Attention vs. Bi-Encoder Representation & Listwise Learning-to-Rank:** Fine-tuning cross-encoders (`deberta-v3-large`, `bge-reranker-v2-m3`) via **Listwise InfoNCE** over **strictly train-only mined hard negatives** directly models fine-grained numeric, entity, and negation alignment across tweet and abstract, pushing `rerank_deberta_large_ft` to `0.7275` solo test MRR@5 — and fusing 10 diverse lexical, dense, cross-encoder, and exact metadata signals pushes the final stack to **`0.7618` test MRR@5**.
6. **Generalization & Avoiding Leakage (`GroupKFold` & Epoch-1 Early Regularization):** Grouping CV folds by `cord_uid` prevents memorization of paper metadata across paraphrased dev tweets, and strictly excluding all 772 dev papers from contrastive/listwise hard-negative mining prevents optimistic validation bias — confirmed by consistent dev-to-test gains across every stage.

---

## 5. How to Run

### Setup
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```
Place the dataset files (`subtask4b_collection_data.pkl`, `subtask4b_query_tweets_{train,dev,test,test_gold}.tsv`) in `data/`.

### Fast Reproduction from Cached Scores (CPU, <30s)
Re-runs 5-fold GroupKFold stacking over all cached retrieval and reranker scores in `experiments/cache/`, regenerates `predictions/test_predictions.tsv` & `predictions/dev_final_stack.tsv`, and scores `dev` via `evaluate_4b.py`:
```powershell
python -m src.pipeline --mode reproduce_from_cache
# To also evaluate against test_gold once:
python -m src.pipeline --mode reproduce_from_cache --eval_test
```

### Full End-to-End Local Run (8 GB+ CUDA GPU)
Runs Stage-1 lexical models (`src/lexical.py`), local dense models (`src/dense.py`), LoRA bi-encoder FT (`src/train_biencoder.py`), Stage-1 fusion (`src/fusion.py`), BGE-M3 ZS/FT + DeBERTa-v3-large FT rerankers (`src/rerank.py`, `src/train_reranker.py`), and final stacking (`src/stacking.py`):
```powershell
python -m src.pipeline --mode full_local
```
Large 4B/8B Kaggle T4x2 feature extraction scripts are provided under `kaggle/` (`exp1_qwen3_emb4b`, `exp3_sota_emb8b_inf7b`, `exp5_qwen3_rerankers`, `exp6_ft_qwen3_reranker4b`).

### Official Scorer
```powershell
python evaluate_4b.py --gold data/subtask4b_query_tweets_dev.tsv --pred predictions/dev_final_stack.tsv
python evaluate_4b.py --gold data/subtask4b_query_tweets_test_gold.tsv --pred predictions/test_predictions.tsv
```

---

## 6. Team

| Name | Roll Number | Contribution |
|---|---|---|
| Manas Choudhary | 24AI10036 | System architecture, Kaggle 4B/8B dense retrieval, LoRA Listwise reranking (`deberta-v3-large`, `bge-reranker-v2-m3`) & GroupKFold stacking |
| Yashit Verma | 24AI10050 | Dense bi-encoders (`Qwen3-Embedding-0.6B`, `BGE-M3`, `BGE-large`), train-only hard-negative mining, LoRA fine-tuning & Stage-1 convex fusion |
| Parth Asati | 24AI10042 | Lexical retrieval suite (`BM25-Bio`, `BM25F`, word+char TF-IDF, `lex_hybrid`), metadata serialization & zero-shot cross-encoder reranking |
| Rohit Mehtre | 24AI10045 | LightGBM LambdaRank ablation, metadata overlap features (`title_jacc`, `num_rec`, `author_hit`), score normalization, dev error analysis & `README.md` |

"""Lexical retrieval suite: BM25, Multi-field BM25F (+ metadata), TF-IDF word+char hybrid.

Generates cached top-K candidate pools & scores for train/dev/test and logs ablations on dev.
"""
from __future__ import annotations

import argparse
import re
from typing import List, Sequence, Tuple

import bm25s
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils import (
    clean_tweet,
    evaluate_rankings,
    load_collection,
    load_queries,
    log_experiment,
    save_predictions,
    save_topk_cache,
    scores_to_rankings,
    PRED_DIR,
)

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "with", "of", "at", "by", "for",
    "to", "from", "in", "on", "out", "over", "under", "into", "about", "as", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "shall", "should", "can", "could", "may", "might", "must", "this", "that",
    "these", "those", "it", "its", "they", "them", "their", "we", "our", "you", "your",
    "he", "she", "his", "her", "i", "my", "me", "not", "no", "so", "than", "too", "very",
    "just", "also", "more", "most", "some", "any", "all", "such", "only", "up", "down",
    "via", "per", "et", "al", "rt", "amp",
}


def tokenize_bio(text: str, remove_stopwords: bool = True) -> List[str]:
    """Biomedical-aware tokenizer preserving hyphenated terms, numbers, and sub-tokens."""
    text = clean_tweet(text).lower()
    # Keep alphanumeric and hyphenated tokens (e.g. covid-19, sars-cov-2, il-6)
    raw = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text)
    tokens: List[str] = []
    for tok in raw:
        if "-" in tok:
            # Add both joined and split parts so "covid-19" matches "covid19" and "covid" + "19"
            joined = tok.replace("-", "")
            if joined not in STOPWORDS:
                tokens.append(joined)
            for part in tok.split("-"):
                if len(part) >= 2 and (not remove_stopwords or part not in STOPWORDS):
                    tokens.append(part)
        else:
            if len(tok) >= 2 or tok.isdigit():
                if not remove_stopwords or tok not in STOPWORDS:
                    tokens.append(tok)
    return tokens


def bm25s_full_scores(
    corpus_tokens: List[List[str]],
    query_tokens: List[List[str]],
    k1: float = 1.5,
    b: float = 0.75,
    method: str = "lucene",
) -> np.ndarray:
    """Compute exact full (N_queries, N_docs) BM25 score matrix using bm25s."""
    retriever = bm25s.BM25(k1=k1, b=b, method=method)
    retriever.index(corpus_tokens, show_progress=False)
    n_docs = len(corpus_tokens)
    results, scores = retriever.retrieve(query_tokens, k=n_docs, show_progress=False)
    # Reconstruct dense matrix (n_q, n_docs) in original doc order
    n_q = len(query_tokens)
    mat = np.zeros((n_q, n_docs), dtype=np.float32)
    row_idx = np.arange(n_q)[:, None]
    mat[row_idx, results] = scores
    return mat


def zscore_rows(mat: np.ndarray) -> np.ndarray:
    mean = mat.mean(axis=1, keepdims=True)
    std = mat.std(axis=1, keepdims=True) + 1e-6
    return (mat - mean) / std


def minmax_rows(mat: np.ndarray) -> np.ndarray:
    mn = mat.min(axis=1, keepdims=True)
    mx = mat.max(axis=1, keepdims=True)
    return (mat - mn) / (mx - mn + 1e-6)


def compute_lexical_matrices(
    col,
    queries_list: Sequence[str],
) -> dict[str, np.ndarray]:
    """Compute multiple lexical retriever score matrices (N_q, N_docs)."""
    titles = col["title"].tolist()
    abstracts = col["abstract"].tolist()
    metas = [
        f"{r.authors} {r.journal} {r.publish_time[:4]}"
        for r in col.itertuples(index=False)
    ]
    full_ta = [f"{t} {a}" for t, a in zip(titles, abstracts)]
    full_rich = [f"{t} {t} {a} {m}" for t, a, m in zip(titles, abstracts, metas)]

    # 1. Raw whitespace BM25 (bm25s Robertson variant, k1=1.5, b=0.75)
    q_ws = [q.lower().split() for q in queries_list]
    c_ws = [d.lower().split() for d in full_ta]
    m_bm25_raw = bm25s_full_scores(c_ws, q_ws, k1=1.5, b=0.75, method="robertson")

    # 2. Biomedical-tokenized BM25 (title + abstract)
    q_bio = [tokenize_bio(q) for q in queries_list]
    c_ta_bio = [tokenize_bio(d) for d in full_ta]
    m_bm25_bio = bm25s_full_scores(c_ta_bio, q_bio, k1=1.2, b=0.65, method="lucene")

    # 3. Multi-field BM25F (title + abstract + metadata separately scored & combined)
    c_title_bio = [tokenize_bio(t) for t in titles]
    c_abs_bio = [tokenize_bio(a) for a in abstracts]
    c_meta_bio = [tokenize_bio(m, remove_stopwords=False) for m in metas]

    s_title = bm25s_full_scores(c_title_bio, q_bio, k1=1.2, b=0.5, method="lucene")
    s_abs = bm25s_full_scores(c_abs_bio, q_bio, k1=1.5, b=0.75, method="lucene")
    s_meta = bm25s_full_scores(c_meta_bio, q_bio, k1=1.2, b=0.3, method="lucene")

    # Combine raw BM25 field scores (weighted linear combination; robust & scale-consistent)
    m_bm25f = 1.6 * s_title + 1.0 * s_abs + 0.35 * s_meta + 0.6 * m_bm25_bio

    # 4. TF-IDF word (1-2 gram) + char_wb (3-5 gram) cosine similarity
    q_clean = [clean_tweet(q).lower() for q in queries_list]
    d_clean = [d.lower() for d in full_rich]

    vec_word = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_features=120000,
        token_pattern=r"(?u)\b[a-z0-9][a-z0-9\-]+\b",
    )
    vec_char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        min_df=3,
        max_features=120000,
    )
    D_w = vec_word.fit_transform(d_clean)
    Q_w = vec_word.transform(q_clean)
    s_tfidf_w = (Q_w @ D_w.T).toarray().astype(np.float32)

    D_c = vec_char.fit_transform(d_clean)
    Q_c = vec_char.transform(q_clean)
    s_tfidf_c = (Q_c @ D_c.T).toarray().astype(np.float32)

    m_tfidf = 0.65 * s_tfidf_w + 0.35 * s_tfidf_c

    # 5. Combined lexical (normalized BM25F + TF-IDF hybrid)
    m_lex_hybrid = 0.60 * minmax_rows(m_bm25f) + 0.40 * minmax_rows(m_tfidf)

    return {
        "lex_bm25_raw": m_bm25_raw,
        "lex_bm25_bio": m_bm25_bio,
        "lex_bm25f_meta": m_bm25f,
        "lex_tfidf_wc": m_tfidf,
        "lex_hybrid": m_lex_hybrid,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["dev"], choices=["train", "dev", "test"])
    parser.add_argument("--top_k", type=int, default=200)
    args = parser.parse_args()

    col = load_collection()
    uids = col["cord_uid"].tolist()

    for split in args.splits:
        qdf = load_queries(split)
        print(f"\n=== Lexical Retrieval on {split} ({len(qdf)} queries) ===")
        matrices = compute_lexical_matrices(col, qdf["tweet_text"].tolist())
        for name, mat in matrices.items():
            rankings, top_idx, top_scores = scores_to_rankings(mat, uids, top_k=args.top_k)
            save_topk_cache(name, split, qdf["post_id"].tolist(), top_idx, top_scores)
            if split == "dev":
                metrics = evaluate_rankings(qdf["cord_uid"].tolist(), rankings)
                print(
                    f"  {name:18s} | MRR@1={metrics['MRR@1']:.4f} MRR@5={metrics['MRR@5']:.4f} "
                    f"R@5={metrics['R@5']:.4f} R@20={metrics['R@20']:.4f} R@50={metrics['R@50']:.4f} R@100={metrics['R@100']:.4f}"
                )
                log_experiment(
                    exp_id=name,
                    stage="lexical",
                    description=f"Lexical retriever: {name}",
                    metrics=metrics,
                    config={"top_k_cached": args.top_k},
                    split="dev",
                )
                save_predictions(qdf["post_id"].tolist(), rankings, PRED_DIR / f"dev_{name}.tsv")
            elif split == "train":
                metrics = evaluate_rankings(qdf["cord_uid"].tolist(), rankings)
                print(
                    f"  {name:18s} (train) | MRR@5={metrics['MRR@5']:.4f} R@50={metrics['R@50']:.4f} R@100={metrics['R@100']:.4f}"
                )
            else:
                save_predictions(qdf["post_id"].tolist(), rankings, PRED_DIR / f"test_{name}.tsv")
                print(f"  {name:18s} (test) cached top-{args.top_k} successfully.")


if __name__ == "__main__":
    main()

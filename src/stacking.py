"""Stage-6 Meta-Ranking & Stacking: compares Convex Simplex Blending, L2 Ridge/Logistic, and LightGBM LambdaRank
strictly via 5-fold GroupKFold (grouped by cord_uid) on dev.
"""
from __future__ import annotations

import argparse
import re
from typing import Dict, List, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.lexical import tokenize_bio
from src.utils import (
    PRED_DIR,
    clean_tweet,
    evaluate_rankings,
    load_collection,
    load_queries,
    load_topk_cache,
    log_experiment,
    save_predictions,
    save_topk_cache,
)


def extract_numbers(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?%?", text.lower()))


def build_candidate_table(
    split: str,
    pool_name: str,
    pool_k: int,
    feature_models: List[str],
    col: pd.DataFrame,
    qdf: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], np.ndarray]:
    """Build (N_q * pool_k, F) feature matrix and candidate indices for a split."""
    pids, pool_idx, _ = load_topk_cache(pool_name, split)
    cand_idx = pool_idx[:, :pool_k]  # (N_q, K)
    n_q, k = cand_idx.shape
    n_docs = len(col)

    # Load each model's cached top-K into dense lookup per query
    model_feats: List[np.ndarray] = []
    feat_names: List[str] = []

    for mname in feature_models:
        _, m_idx, m_sc = load_topk_cache(mname, split)
        m_dense = np.full((n_q, n_docs), np.nan, dtype=np.float32)
        m_rank = np.full((n_q, n_docs), 999.0, dtype=np.float32)
        rows = np.arange(n_q)[:, None]
        m_dense[rows, m_idx] = m_sc
        m_rank[rows, m_idx] = np.arange(1, m_idx.shape[1] + 1, dtype=np.float32)[None, :]

        # Extract values for candidates
        raw_c = m_dense[rows, cand_idx]  # (N_q, K)
        rk_c = m_rank[rows, cand_idx]
        rr_c = np.where(rk_c < 999.0, 1.0 / (rk_c + 1.0), 0.0)

        # Fill missing with min_score - 0.5*std per query
        row_min = np.nanmin(raw_c, axis=1, keepdims=True)
        row_min = np.where(np.isnan(row_min), 0.0, row_min)
        raw_filled = np.where(np.isnan(raw_c), row_min - 1.0, raw_c)

        mean = raw_filled.mean(axis=1, keepdims=True)
        std = raw_filled.std(axis=1, keepdims=True) + 1e-6
        z_c = (raw_filled - mean) / std

        rmin = raw_filled.min(axis=1, keepdims=True)
        rmax = raw_filled.max(axis=1, keepdims=True)
        mm_c = (raw_filled - rmin) / (rmax - rmin + 1e-6)
        margin_c = raw_filled - rmax

        model_feats.extend([
            z_c.reshape(-1),
            mm_c.reshape(-1),
            margin_c.reshape(-1),
            rr_c.reshape(-1),
        ])
        feat_names.extend([
            f"{mname}_z",
            f"{mname}_mm",
            f"{mname}_margin",
            f"{mname}_rr",
        ])

    # Precompute collection metadata tokens for fast lexical/meta signal features
    titles = col["title"].tolist()
    abstracts = col["abstract"].tolist()
    journals = [j.lower().strip() for j in col["journal"].tolist()]
    years = [p.strip()[:4] for p in col["publish_time"].tolist()]
    author_surnames = [
        [a.split(",")[0].strip().lower() for a in auth.split(";")[:4] if len(a.split(",")[0].strip()) >= 4]
        for auth in col["authors"].tolist()
    ]
    title_toks = [set(tokenize_bio(t)) for t in titles]
    abs_toks = [set(tokenize_bio(a)) for a in abstracts]
    doc_nums = [extract_numbers(f"{t} {a}") for t, a in zip(titles, abstracts)]

    tweets = qdf["tweet_text"].tolist()
    n_rows = n_q * k
    title_jacc = np.zeros(n_rows, dtype=np.float32)
    title_rec = np.zeros(n_rows, dtype=np.float32)
    abs_rec = np.zeros(n_rows, dtype=np.float32)
    num_rec = np.zeros(n_rows, dtype=np.float32)
    journal_hit = np.zeros(n_rows, dtype=np.float32)
    author_hit = np.zeros(n_rows, dtype=np.float32)
    year_hit = np.zeros(n_rows, dtype=np.float32)

    idx_flat = 0
    for qi, tw in enumerate(tweets):
        tw_low = clean_tweet(tw).lower()
        q_toks = set(tokenize_bio(tw))
        q_nums = extract_numbers(tw_low)
        nq = max(len(q_toks), 1)
        nn = len(q_nums)
        for di in cand_idx[qi]:
            di = int(di)
            tt = title_toks[di]
            at = abs_toks[di]
            inter_t = len(q_toks & tt)
            union_t = len(q_toks | tt)
            title_jacc[idx_flat] = inter_t / max(union_t, 1)
            title_rec[idx_flat] = inter_t / nq
            abs_rec[idx_flat] = len(q_toks & at) / nq
            if nn > 0:
                num_rec[idx_flat] = len(q_nums & doc_nums[di]) / nn
            j = journals[di]
            if len(j) >= 3 and j in tw_low:
                journal_hit[idx_flat] = 1.0
            if any(sn in tw_low for sn in author_surnames[di]):
                author_hit[idx_flat] = 1.0
            yr = years[di]
            if yr.isdigit() and yr in tw_low:
                year_hit[idx_flat] = 1.0
            idx_flat += 1

    meta_feats = [title_jacc, title_rec, abs_rec, num_rec, journal_hit, author_hit, year_hit]
    meta_names = ["title_jacc", "title_rec", "abs_rec", "num_rec", "journal_hit", "author_hit", "year_hit"]

    X = np.column_stack(model_feats + meta_feats).astype(np.float32)
    feat_names.extend(meta_names)
    return pids, cand_idx, X, feat_names, np.repeat(np.arange(n_q), k)


def score_mrr_at_k(cand_idx: np.ndarray, scores_2d: np.ndarray, gold_idx: np.ndarray) -> Dict[str, float]:
    order = np.argsort(-scores_2d, axis=1)
    sorted_idx = np.take_along_axis(cand_idx, order, axis=1)
    n = len(gold_idx)
    mrr1 = mrr5 = mrr10 = r5 = 0.0
    for g, row in zip(gold_idx, sorted_idx):
        hits = np.where(row == g)[0]
        if len(hits) > 0:
            rk = int(hits[0]) + 1
            if rk == 1:
                mrr1 += 1.0
            if rk <= 5:
                mrr5 += 1.0 / rk
                r5 += 1.0
            if rk <= 10:
                mrr10 += 1.0 / rk
    return {
        "MRR@1": round(mrr1 / n, 6),
        "MRR@5": round(mrr5 / n, 6),
        "MRR@10": round(mrr10 / n, 6),
        "R@5": round(r5 / n, 6),
    }


def optimize_convex_blend(
    cand_idx: np.ndarray,
    z_mats: List[np.ndarray],
    gold_idx: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """5-fold GroupKFold convex optimization over per-query z-scored model scores."""
    n_q, k = cand_idx.shape
    n_m = len(z_mats)
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.zeros((n_q, k), dtype=np.float32)
    fold_ws = []
    rng = np.random.default_rng(42)

    def eval_w(ms, w, g):
        comb = np.zeros_like(ms[0])
        for wi, mi in zip(w, ms):
            comb += wi * mi
        top5 = np.argpartition(-comb, 4, axis=1)[:, :5]
        ts = np.take_along_axis(comb, top5, axis=1)
        ord_ = np.argsort(-ts, axis=1)
        top5_doc = np.take_along_axis(cand_idx if len(comb) == n_q else cand_idx_sub, np.take_along_axis(top5, ord_, axis=1), axis=1)
        m = (top5_doc == g[:, None])
        return float(np.where(m.any(axis=1), 1.0 / (m.argmax(axis=1) + 1.0), 0.0).mean())

    for tr, va in gkf.split(np.zeros(n_q), gold_idx, groups):
        tr_ms = [m[tr] for m in z_mats]
        tr_g = gold_idx[tr]
        cand_idx_sub = cand_idx[tr]

        best_w = np.ones(n_m, dtype=np.float32) / n_m
        best_sc = eval_w(tr_ms, best_w, tr_g)
        cands = np.vstack([
            np.eye(n_m),
            np.ones((1, n_m)) / n_m,
            rng.dirichlet(np.ones(n_m), size=400),
            rng.dirichlet(np.full(n_m, 2.0), size=200),
        ])
        for w in cands:
            sc = eval_w(tr_ms, w, tr_g)
            if sc > best_sc:
                best_sc = sc
                best_w = w.copy()

        for step in [0.10, 0.04, 0.015]:
            improved = True
            while improved:
                improved = False
                for j in range(n_m):
                    for delta in [-step, step]:
                        w_try = best_w.copy()
                        w_try[j] = max(0.0, w_try[j] + delta)
                        if w_try.sum() <= 0:
                            continue
                        w_try /= w_try.sum()
                        sc = eval_w(tr_ms, w_try, tr_g)
                        if sc > best_sc + 1e-6:
                            best_sc = sc
                            best_w = w_try
                            improved = True

        fold_ws.append(best_w)
        comb_va = np.zeros((len(va), k), dtype=np.float32)
        for wi, mi in zip(best_w, z_mats):
            comb_va += wi * mi[va]
        oof[va] = comb_va

    mean_w = np.mean(fold_ws, axis=0)
    mean_w /= mean_w.sum()
    return mean_w, oof, score_mrr_at_k(cand_idx, oof, gold_idx)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_id", default="final_stack")
    parser.add_argument("--pool", default="pool_stage1")
    parser.add_argument("--pool_k", type=int, default=50)
    parser.add_argument("--models", nargs="+", required=True)
    args = parser.parse_args()

    col = load_collection()
    uids = col["cord_uid"].tolist()
    uid_arr = np.asarray(uids)
    uid2idx = {u: i for i, u in enumerate(uids)}

    dev_df = load_queries("dev")
    test_df = load_queries("test")
    gold_idx = np.array([uid2idx[u] for u in dev_df["cord_uid"].tolist()], dtype=np.int32)
    groups = dev_df["cord_uid"].values

    print(f"Building feature matrices for {len(args.models)} models over {args.pool}@{args.pool_k}...")
    dev_pids, dev_cand, X_dev, feat_names, _ = build_candidate_table("dev", args.pool, args.pool_k, args.models, col, dev_df)
    test_pids, test_cand, X_test, _, _ = build_candidate_table("test", args.pool, args.pool_k, args.models, col, test_df)

    n_q, k = dev_cand.shape
    y_dev = (dev_cand == gold_idx[:, None]).astype(np.int32).reshape(-1)

    # Extract per-model z-score matrices (N_q, K) for convex blend
    z_mats_dev = [X_dev[:, feat_names.index(f"{m}_z")].reshape(n_q, k) for m in args.models]
    z_mats_test = [X_test[:, feat_names.index(f"{m}_z")].reshape(len(test_df), k) for m in args.models]

    # 1. Convex Simplex Blend (5-fold GroupKFold OOF)
    mean_w, oof_convex, m_convex = optimize_convex_blend(dev_cand, z_mats_dev, gold_idx, groups, n_splits=5)
    w_dict = {m: round(float(w), 4) for m, w in zip(args.models, mean_w)}
    print(f"\n[Method A: Convex Z-Score Blend] 5-Fold GroupKFold OOF: {m_convex}")
    print("  Weights:", w_dict)

    # 2a. L2-Regularized Logistic Regression Meta-Ranker (5-fold GroupKFold OOF)
    gkf = GroupKFold(n_splits=5)
    oof_lr = np.zeros(len(y_dev), dtype=np.float32)
    test_lr = np.zeros(len(X_test), dtype=np.float32)
    for tr_q, va_q in gkf.split(np.zeros(n_q), gold_idx, groups):
        tr_mask = np.repeat(np.isin(np.arange(n_q), tr_q), k)
        va_mask = ~tr_mask
        clf = LogisticRegression(C=0.2, max_iter=1000)
        clf.fit(X_dev[tr_mask], y_dev[tr_mask])
        oof_lr[va_mask] = clf.decision_function(X_dev[va_mask])
        test_lr += clf.decision_function(X_test) / 5.0
    oof_lr_2d = oof_lr.reshape(n_q, k)
    m_lr = score_mrr_at_k(dev_cand, oof_lr_2d, gold_idx)
    print(f"\n[Method B1: L2 Logistic Meta-Ranker (+metadata)] 5-Fold GroupKFold OOF: {m_lr}")

    # 2b. Standardized L2-Regularized Logistic Meta-Ranker (5-fold GroupKFold OOF)
    oof_lrs = np.zeros(len(y_dev), dtype=np.float32)
    test_lrs = np.zeros(len(X_test), dtype=np.float32)
    for tr_q, va_q in gkf.split(np.zeros(n_q), gold_idx, groups):
        tr_mask = np.repeat(np.isin(np.arange(n_q), tr_q), k)
        va_mask = ~tr_mask
        clf_s = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
        clf_s.fit(X_dev[tr_mask], y_dev[tr_mask])
        oof_lrs[va_mask] = clf_s.decision_function(X_dev[va_mask])
        test_lrs += clf_s.decision_function(X_test) / 5.0
    oof_lrs_2d = oof_lrs.reshape(n_q, k)
    m_lrs = score_mrr_at_k(dev_cand, oof_lrs_2d, gold_idx)
    print(f"\n[Method B2: Scaled L2 Logistic Meta-Ranker (+metadata)] 5-Fold GroupKFold OOF: {m_lrs}")

    # 3. LightGBM LambdaRank (5-fold GroupKFold OOF)
    oof_lgb = np.zeros(len(y_dev), dtype=np.float32)
    test_lgb = np.zeros(len(X_test), dtype=np.float32)
    for tr_q, va_q in gkf.split(np.zeros(n_q), gold_idx, groups):
        tr_mask = np.repeat(np.isin(np.arange(n_q), tr_q), k)
        va_mask = ~tr_mask
        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=150,
            learning_rate=0.03,
            num_leaves=7,
            max_depth=3,
            min_child_samples=60,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42,
            verbose=-1,
        )
        ranker.fit(
            X_dev[tr_mask], y_dev[tr_mask],
            group=[k] * len(tr_q),
            eval_set=[(X_dev[va_mask], y_dev[va_mask])],
            eval_group=[[k] * len(va_q)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        oof_lgb[va_mask] = ranker.predict(X_dev[va_mask])
        test_lgb += ranker.predict(X_test) / 5.0
    oof_lgb_2d = oof_lgb.reshape(n_q, k)
    m_lgb = score_mrr_at_k(dev_cand, oof_lgb_2d, gold_idx)
    print(f"\n[Method C: LightGBM LambdaRank (+metadata)] 5-Fold GroupKFold OOF: {m_lgb}")

    # 4. 50/50 Per-Query Z-Score Blend of Best L2 Logistic + LightGBM LambdaRank
    best_lr_oof = oof_lrs_2d if m_lrs["MRR@5"] >= m_lr["MRR@5"] else oof_lr_2d
    best_lr_test = test_lrs.reshape(len(test_df), k) if m_lrs["MRR@5"] >= m_lr["MRR@5"] else test_lr.reshape(len(test_df), k)
    def znorm2d(mat):
        return (mat - mat.mean(axis=1, keepdims=True)) / (mat.std(axis=1, keepdims=True) + 1e-6)
    oof_blend_ml = 0.5 * znorm2d(best_lr_oof) + 0.5 * znorm2d(oof_lgb_2d)
    test_blend_ml = 0.5 * znorm2d(best_lr_test) + 0.5 * znorm2d(test_lgb.reshape(len(test_df), k))
    m_blend_ml = score_mrr_at_k(dev_cand, oof_blend_ml, gold_idx)
    print(f"\n[Method D: 50/50 Z-Blend (Logistic + LambdaRank)] 5-Fold GroupKFold OOF: {m_blend_ml}")

    # Select best method strictly on GroupKFold OOF MRR@5
    candidates = [
        ("convex", m_convex, oof_convex, sum(wi * mi for wi, mi in zip(mean_w, z_mats_test))),
        ("logreg_meta", m_lr, oof_lr_2d, test_lr.reshape(len(test_df), k)),
        ("scaled_logreg_meta", m_lrs, oof_lrs_2d, test_lrs.reshape(len(test_df), k)),
        ("lgbm_lambdarank", m_lgb, oof_lgb_2d, test_lgb.reshape(len(test_df), k)),
        ("blend_logreg_lgbm", m_blend_ml, oof_blend_ml, test_blend_ml),
    ]
    best_name, best_metrics, best_oof, test_scores = max(candidates, key=lambda x: x[1]["MRR@5"])

    print(f"\n>>> SELECTED FINAL STACKER: {best_name} | 5-Fold GroupKFold OOF: {best_metrics}")

    # Evaluate full dev rankings & cache final dev/test
    ord_d = np.argsort(-best_oof, axis=1)
    sorted_dev_idx = np.take_along_axis(dev_cand, ord_d, axis=1)
    sorted_dev_sc = np.take_along_axis(best_oof, ord_d, axis=1)
    dev_rankings = [uid_arr[r].tolist() for r in sorted_dev_idx]
    full_dev_metrics = evaluate_rankings(dev_df["cord_uid"].tolist(), dev_rankings)

    save_topk_cache(args.exp_id, "dev", dev_pids, sorted_dev_idx, sorted_dev_sc)
    save_predictions(dev_pids.tolist(), dev_rankings, PRED_DIR / f"dev_{args.exp_id}.tsv")

    ord_t = np.argsort(-test_scores, axis=1)
    sorted_test_idx = np.take_along_axis(test_cand, ord_t, axis=1)
    sorted_test_sc = np.take_along_axis(test_scores, ord_t, axis=1)
    test_rankings = [uid_arr[r].tolist() for r in sorted_test_idx]
    save_topk_cache(args.exp_id, "test", test_pids, sorted_test_idx, sorted_test_sc)
    save_predictions(test_pids.tolist(), test_rankings, PRED_DIR / "test_predictions.tsv")

    log_experiment(
        exp_id=f"{args.exp_id}_{best_name}",
        stage="stacking",
        description=f"5-fold GroupKFold OOF {best_name} over {len(args.models)} models",
        metrics=full_dev_metrics,
        config={"selected": best_name, "oof_mrr5": best_metrics["MRR@5"], "weights": w_dict, "models": args.models},
        split="dev",
    )
    print(f"Saved final predictions -> predictions/test_predictions.tsv and predictions/dev_{args.exp_id}.tsv")


if __name__ == "__main__":
    main()

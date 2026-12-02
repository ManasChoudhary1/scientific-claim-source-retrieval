"""Hybrid rank fusion (RRF, normalized linear blending, GroupKFold-validated optimization) & candidate pool builder."""
from __future__ import annotations

import argparse
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from src.utils import (
    CACHE_DIR,
    PRED_DIR,
    evaluate_rankings,
    load_collection,
    load_queries,
    load_topk_cache,
    log_experiment,
    save_predictions,
    save_topk_cache,
    scores_to_rankings,
)


def topk_to_dense_matrix(
    top_idx: np.ndarray,
    top_scores: np.ndarray,
    n_docs: int,
    norm: str = "minmax",
    rrf_k: int = 60,
) -> np.ndarray:
    """Convert cached (N_q, K) top-k indices & scores into a normalized (N_q, N_docs) float32 matrix."""
    n_q, k = top_idx.shape
    mat = np.zeros((n_q, n_docs), dtype=np.float32)
    rows = np.arange(n_q)[:, None]

    if norm == "rrf":
        ranks = np.arange(1, k + 1, dtype=np.float32)[None, :]
        vals = 1.0 / (rrf_k + ranks)
        mat[rows, top_idx] = vals
    elif norm == "minmax":
        s_min = top_scores.min(axis=1, keepdims=True)
        s_max = top_scores.max(axis=1, keepdims=True)
        vals = (top_scores - s_min) / (s_max - s_min + 1e-6)
        mat[rows, top_idx] = vals
    elif norm == "zscore_pos":
        # Shift so unretrieved docs sit at 0.0 and retrieved docs are > 0
        mean = top_scores.mean(axis=1, keepdims=True)
        std = top_scores.std(axis=1, keepdims=True) + 1e-6
        z = (top_scores - mean) / std
        z = z - z.min(axis=1, keepdims=True) + 0.1
        mat[rows, top_idx] = z
    elif norm == "raw":
        floor = top_scores.min(axis=1, keepdims=True) - 1.0
        mat[:] = floor
        mat[rows, top_idx] = top_scores
    else:
        raise ValueError(f"Unknown norm: {norm}")
    return mat


def fuse_models(
    model_weights: Dict[str, float],
    split: str,
    n_docs: int,
    norm: str = "minmax",
    rrf_k: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fuse multiple cached top-K models into a combined (N_q, N_docs) score matrix."""
    combined = None
    post_ids = None
    for name, w in model_weights.items():
        if w == 0:
            continue
        pids, top_idx, top_scores = load_topk_cache(name, split)
        if post_ids is None:
            post_ids = pids
        mat = topk_to_dense_matrix(top_idx, top_scores, n_docs=n_docs, norm=norm, rrf_k=rrf_k)
        if combined is None:
            combined = w * mat
        else:
            combined += w * mat
    assert combined is not None and post_ids is not None
    return post_ids, combined


def compute_mrr5_fast(scores_list: List[np.ndarray], weights: np.ndarray, gold_doc_idx: np.ndarray) -> float:
    """Fast exact MRR@5 evaluation on preloaded (N_q, N_docs) or (N_q, K) matrices."""
    comb = np.zeros_like(scores_list[0])
    for w, m in zip(weights, scores_list):
        comb += w * m
    # Check top-5 per row
    top5 = np.argpartition(-comb, 4, axis=1)[:, :5]
    top5_s = np.take_along_axis(comb, top5, axis=1)
    ord_ = np.argsort(-top5_s, axis=1)
    top5 = np.take_along_axis(top5, ord_, axis=1)
    matches = (top5 == gold_doc_idx[:, None])
    # reciprocal rank
    rr = np.where(matches.any(axis=1), 1.0 / (matches.argmax(axis=1) + 1.0), 0.0)
    return float(rr.mean())


def optimize_weights_groupkfold(
    model_names: List[str],
    dev_df,
    col,
    norm: str = "minmax",
    n_splits: int = 5,
) -> Tuple[Dict[str, float], float, float]:
    """Find simplex weights via 5-fold GroupKFold (grouped by cord_uid) to guard against overfitting."""
    n_docs = len(col)
    uid2idx = {u: i for i, u in enumerate(col["cord_uid"].tolist())}
    gold_idx = np.array([uid2idx[u] for u in dev_df["cord_uid"].tolist()], dtype=np.int32)
    groups = dev_df["cord_uid"].values

    mats = []
    for name in model_names:
        _, tidx, tsc = load_topk_cache(name, "dev")
        mats.append(topk_to_dense_matrix(tidx, tsc, n_docs=n_docs, norm=norm))

    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros((len(dev_df), n_docs), dtype=np.float32)
    fold_weights = []

    n_m = len(model_names)
    rng = np.random.default_rng(42)

    for fold, (tr, va) in enumerate(gkf.split(np.zeros(len(dev_df)), gold_idx, groups)):
        tr_mats = [m[tr] for m in mats]
        tr_gold = gold_idx[tr]

        # Random Dirichlet search + coordinate refinement (robust for non-smooth MRR@5!)
        best_w = np.ones(n_m, dtype=np.float32) / n_m
        best_sc = compute_mrr5_fast(tr_mats, best_w, tr_gold)

        candidates = np.vstack([
            np.eye(n_m),
            np.ones((1, n_m)) / n_m,
            rng.dirichlet(np.ones(n_m), size=250),
            rng.dirichlet(np.full(n_m, 2.0), size=150),
        ])
        for w in candidates:
            sc = compute_mrr5_fast(tr_mats, w, tr_gold)
            if sc > best_sc:
                best_sc = sc
                best_w = w.copy()

        # Local coordinate polish around best_w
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
                        sc = compute_mrr5_fast(tr_mats, w_try, tr_gold)
                        if sc > best_sc + 1e-6:
                            best_sc = sc
                            best_w = w_try
                            improved = True

        fold_weights.append(best_w)
        comb_va = np.zeros((len(va), n_docs), dtype=np.float32)
        for w, m in zip(best_w, mats):
            comb_va += w * m[va]
        oof_preds[va] = comb_va

    mean_w = np.mean(fold_weights, axis=0)
    mean_w = mean_w / mean_w.sum()

    # Evaluate OOF MRR@5 and full mean_w MRR@5
    oof_mrr5 = compute_mrr5_fast([oof_preds], np.array([1.0]), gold_idx)
    full_mrr5 = compute_mrr5_fast(mats, mean_w, gold_idx)
    weight_dict = {m: round(float(w), 4) for m, w in zip(model_names, mean_w)}
    return weight_dict, oof_mrr5, full_mrr5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_id", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--weights", nargs="+", type=float, default=None)
    parser.add_argument("--norm", default="minmax", choices=["minmax", "rrf", "zscore_pos", "raw"])
    parser.add_argument("--rrf_k", type=int, default=60)
    parser.add_argument("--optimize", action="store_true")
    parser.add_argument("--splits", nargs="+", default=["dev", "test"])
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument("--stage", default="fusion")
    args = parser.parse_args()

    col = load_collection()
    uids = col["cord_uid"].tolist()
    n_docs = len(col)
    dev_df = load_queries("dev")

    if args.optimize:
        weight_dict, oof_mrr5, full_mrr5 = optimize_weights_groupkfold(
            args.models, dev_df, col, norm=args.norm
        )
        print(f"5-Fold GroupKFold OOF MRR@5 = {oof_mrr5:.4f} | Mean-weight MRR@5 = {full_mrr5:.4f}")
        print("Learned weights:", weight_dict)
    else:
        ws = args.weights if args.weights else [1.0 / len(args.models)] * len(args.models)
        weight_dict = dict(zip(args.models, ws))

    for split in args.splits:
        pids, comb = fuse_models(weight_dict, split=split, n_docs=n_docs, norm=args.norm, rrf_k=args.rrf_k)
        rankings, top_idx, top_scores = scores_to_rankings(comb, uids, top_k=args.top_k)
        save_topk_cache(args.exp_id, split, pids, top_idx, top_scores)
        if split == "dev":
            metrics = evaluate_rankings(dev_df["cord_uid"].tolist(), rankings)
            print(
                f"[{args.exp_id}] DEV | MRR@1={metrics['MRR@1']:.4f} MRR@5={metrics['MRR@5']:.4f} "
                f"R@5={metrics['R@5']:.4f} R@20={metrics['R@20']:.4f} R@50={metrics['R@50']:.4f} R@100={metrics['R@100']:.4f}"
            )
            log_experiment(
                exp_id=args.exp_id,
                stage=args.stage,
                description=f"Fusion ({args.norm}): {weight_dict}",
                metrics=metrics,
                config={"norm": args.norm, "weights": weight_dict},
                split="dev",
            )
            save_predictions(pids.tolist(), rankings, PRED_DIR / f"dev_{args.exp_id}.tsv")
        else:
            print(f"[{args.exp_id}] {split} cached top-{args.top_k}.")


if __name__ == "__main__":
    main()

"""Shared utilities for data loading, formatting, evaluation, caching, and experiment logging."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
EXP_DIR = ROOT_DIR / "experiments"
CACHE_DIR = EXP_DIR / "cache"
PRED_DIR = ROOT_DIR / "predictions"

EXP_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)


def load_collection(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = pd.read_pickle(data_dir / "subtask4b_collection_data.pkl").reset_index(drop=True)
    df["cord_uid"] = df["cord_uid"].astype(str)
    for col in ["title", "abstract", "authors", "journal", "publish_time", "source_x"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    return df


def load_queries(split: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load train, dev, or test queries. Refuses test_gold to enforce protocol."""
    assert split in {"train", "dev", "test"}, f"Invalid split: {split}"
    path = data_dir / f"subtask4b_query_tweets_{split}.tsv"
    df = pd.read_csv(path, sep="\t", dtype=str)
    df["post_id"] = df["post_id"].astype(str)
    df["tweet_text"] = df["tweet_text"].fillna("").astype(str)
    if "cord_uid" in df.columns:
        df["cord_uid"] = df["cord_uid"].astype(str)
    return df


def clean_tweet(text: str) -> str:
    """Light tweet cleaning that preserves scientific terms, numbers, and hashtags words."""
    text = re.sub(r"https?://\S+", " ", text)
    text = text.replace("#", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def format_authors(authors: str, max_authors: int = 5) -> str:
    if not authors:
        return ""
    parts = [a.strip() for a in authors.split(";") if a.strip()]
    if len(parts) > max_authors:
        return "; ".join(parts[:max_authors]) + " et al."
    return "; ".join(parts)


def build_doc_texts(col: pd.DataFrame, mode: str = "rich") -> List[str]:
    """Build document text representations for each paper in the collection."""
    texts: List[str] = []
    for row in col.itertuples(index=False):
        title = row.title.strip()
        abstract = row.abstract.strip()
        if mode == "title_abstract":
            texts.append(f"{title}. {abstract}".strip())
        elif mode == "rich":
            journal = row.journal.strip()
            pub = row.publish_time.strip()
            auth = format_authors(row.authors, max_authors=4)
            meta_parts = []
            if journal:
                meta_parts.append(f"Journal: {journal}")
            if pub:
                meta_parts.append(f"Date: {pub}")
            if auth:
                meta_parts.append(f"Authors: {auth}")
            meta = " | ".join(meta_parts)
            if meta:
                texts.append(f"Title: {title}\n{meta}\nAbstract: {abstract}")
            else:
                texts.append(f"Title: {title}\nAbstract: {abstract}")
        elif mode == "compact_meta":
            journal = row.journal.strip()
            year = row.publish_time.strip()[:4]
            auth = format_authors(row.authors, max_authors=3)
            prefix = f"{title}"
            if journal or year:
                prefix += f" [{journal} {year}]".replace(" ]", "]").replace("[ ", "[")
            if auth:
                prefix += f" ({auth})"
            texts.append(f"{prefix}. {abstract}")
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return texts


def evaluate_rankings(
    gold_uids: Sequence[str],
    ranked_uids: Sequence[Sequence[str]],
    ks: Sequence[int] = (1, 5, 10, 20, 50, 100),
) -> Dict[str, float]:
    """Compute MRR@1, MRR@5, MRR@10 and Recall@k."""
    n = len(gold_uids)
    mrr = {k: 0.0 for k in (1, 5, 10)}
    recall = {k: 0.0 for k in ks}
    for gold, preds in zip(gold_uids, ranked_uids):
        try:
            rank = preds.index(gold) + 1
        except ValueError:
            rank = None
        if rank is not None:
            for k in mrr:
                if rank <= k:
                    mrr[k] += 1.0 / rank
            for k in recall:
                if rank <= k:
                    recall[k] += 1.0
    out: Dict[str, float] = {}
    for k, v in mrr.items():
        out[f"MRR@{k}"] = round(v / n, 6)
    for k, v in recall.items():
        out[f"R@{k}"] = round(v / n, 6)
    return out


def scores_to_rankings(
    score_matrix: np.ndarray,
    cord_uids: Sequence[str],
    top_k: int = 100,
) -> Tuple[List[List[str]], np.ndarray, np.ndarray]:
    """Convert (N_queries, N_docs) score matrix to top-k uid lists, indices, and scores."""
    n_q, n_d = score_matrix.shape
    k = min(top_k, n_d)
    # argpartition for fast top-k then sort
    part_idx = np.argpartition(-score_matrix, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(score_matrix, part_idx, axis=1)
    order = np.argsort(-part_scores, axis=1)
    top_idx = np.take_along_axis(part_idx, order, axis=1)
    top_scores = np.take_along_axis(part_scores, order, axis=1)
    uid_arr = np.asarray(cord_uids)
    rankings = [uid_arr[row].tolist() for row in top_idx]
    return rankings, top_idx, top_scores


def save_predictions(
    post_ids: Sequence[str],
    ranked_uids: Sequence[Sequence[str]],
    output_path: Path,
    top_k: int = 5,
) -> None:
    df = pd.DataFrame({
        "post_id": list(post_ids),
        "preds": [str(list(r[:top_k])) for r in ranked_uids],
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, sep="\t", index=False)


def save_topk_cache(
    name: str,
    split: str,
    post_ids: Sequence[str],
    top_idx: np.ndarray,
    top_scores: np.ndarray,
) -> Path:
    """Save top-K candidate indices & scores for fast fusion / reranking later."""
    path = CACHE_DIR / f"{name}__{split}.npz"
    np.savez_compressed(
        path,
        post_ids=np.asarray(post_ids),
        top_idx=top_idx.astype(np.int32),
        top_scores=top_scores.astype(np.float32),
    )
    return path


def load_topk_cache(name: str, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = CACHE_DIR / f"{name}__{split}.npz"
    data = np.load(path, allow_pickle=True)
    return data["post_ids"], data["top_idx"], data["top_scores"]


def log_experiment(
    exp_id: str,
    stage: str,
    description: str,
    metrics: Dict[str, float],
    config: Optional[Dict[str, Any]] = None,
    split: str = "dev",
) -> None:
    """Append an experiment record to experiments/log.jsonl and update experiments/summary.md."""
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "exp_id": exp_id,
        "stage": stage,
        "split": split,
        "description": description,
        "metrics": metrics,
        "config": config or {},
    }
    log_path = EXP_DIR / "log.jsonl"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    _refresh_summary_md(log_path, EXP_DIR / "summary.md")


def _refresh_summary_md(log_path: Path, summary_path: Path) -> None:
    records = []
    if log_path.exists():
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    lines = [
        "# Experiment Log Summary",
        "",
        "| Exp ID | Stage | Split | MRR@1 | MRR@5 | MRR@10 | R@5 | R@20 | R@50 | R@100 | Description |",
        "|--------|-------|-------|------:|------:|-------:|----:|-----:|-----:|------:|-------------|",
    ]
    for r in records:
        m = r.get("metrics", {})
        fmt = lambda k: f"{m[k]:.4f}" if k in m else "-"
        lines.append(
            f"| `{r['exp_id']}` | {r['stage']} | {r['split']} | "
            f"{fmt('MRR@1')} | **{fmt('MRR@5')}** | {fmt('MRR@10')} | "
            f"{fmt('R@5')} | {fmt('R@20')} | {fmt('R@50')} | {fmt('R@100')} | "
            f"{r['description']} |"
        )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

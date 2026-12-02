"""Kaggle T4x2 Kernel 2: Parallel Fine-Tuning of Two Diverse Bi-Encoders with Hard Negatives.

GPU 0: Fine-tunes intfloat/e5-large-v2 (335M)
GPU 1: Fine-tunes BAAI/bge-large-en-v1.5 (335M)

Uses clean subprocesses with CUDA_VISIBLE_DEVICES=0 and CUDA_VISIBLE_DEVICES=1 so the
parent process holds 0 CUDA memory and SentenceTransformerTrainer never triggers DataParallel.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def ensure_pkgs():
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "bm25s", "sentence-transformers>=3.3.0", "accelerate", "datasets",
    ])


DATA_DIR = Path("/kaggle/input/checkthat2025-4b-data")
if not DATA_DIR.exists():
    for root, dirs, files in os.walk("/kaggle/input"):
        if "subtask4b_collection_data.pkl" in files:
            DATA_DIR = Path(root)
            break
OUT_DIR = Path("/kaggle/working")

STOPWORDS = {
    "a","an","the","and","or","but","if","with","of","at","by","for","to","from","in","on",
    "as","is","are","was","were","be","been","have","has","had","do","does","did","will",
    "would","can","could","may","might","this","that","these","those","it","its","they",
    "them","their","we","our","you","your","not","no","so","than","too","very","just","also",
}


def clean_tweet(text: str) -> str:
    text = re.sub(r"https?://\S+", " ", str(text))
    text = text.replace("#", " ")
    return re.sub(r"\s+", " ", text).strip()


def tokenize_bio(text: str):
    text = clean_tweet(text).lower()
    raw = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text)
    toks = []
    for tok in raw:
        if "-" in tok:
            j = tok.replace("-", "")
            if j not in STOPWORDS:
                toks.append(j)
            for p in tok.split("-"):
                if len(p) >= 2 and p not in STOPWORDS:
                    toks.append(p)
        elif (len(tok) >= 2 or tok.isdigit()) and tok not in STOPWORDS:
            toks.append(tok)
    return toks


def format_authors(authors: str, max_authors: int = 4) -> str:
    if not authors:
        return ""
    parts = [a.strip() for a in str(authors).split(";") if a.strip()]
    if len(parts) > max_authors:
        return "; ".join(parts[:max_authors]) + " et al."
    return "; ".join(parts)


def build_rich_docs(col):
    texts = []
    for r in col.itertuples(index=False):
        title = str(r.title).strip()
        abstract = str(r.abstract).strip()
        meta_parts = []
        if str(r.journal).strip():
            meta_parts.append(f"Journal: {str(r.journal).strip()}")
        if str(r.publish_time).strip():
            meta_parts.append(f"Date: {str(r.publish_time).strip()}")
        auth = format_authors(r.authors, 4)
        if auth:
            meta_parts.append(f"Authors: {auth}")
        meta = " | ".join(meta_parts)
        if meta:
            texts.append(f"Title: {title}\n{meta}\nAbstract: {abstract}")
        else:
            texts.append(f"Title: {title}\nAbstract: {abstract}")
    return texts


def mine_train_only_hard_negatives(col, train_df, n_neg=15):
    import bm25s
    train_uids = set(train_df["cord_uid"].astype(str).unique())
    train_col = col[col["cord_uid"].isin(train_uids).values].reset_index(drop=True)
    t_uids = train_col["cord_uid"].tolist()

    corpus_text = [
        f"{r.title} {r.title} {r.abstract} {r.authors} {r.journal} {r.publish_time[:4]}"
        for r in train_col.itertuples(index=False)
    ]
    corpus_toks = [tokenize_bio(d) for d in corpus_text]
    query_toks = [tokenize_bio(q) for q in train_df["tweet_text"].tolist()]

    retriever = bm25s.BM25(k1=1.2, b=0.65, method="lucene")
    retriever.index(corpus_toks, show_progress=False)
    results, _ = retriever.retrieve(query_toks, k=n_neg + 5, show_progress=False)

    neg_map = []
    for gold_uid, row in zip(train_df["cord_uid"].tolist(), results):
        negs = [t_uids[idx] for idx in row if t_uids[idx] != gold_uid][:n_neg]
        neg_map.append(negs)
    return neg_map


def eval_mrr(gold_uids, top_idx, uids):
    import numpy as np
    uid_arr = np.asarray(uids)
    mrr1 = mrr5 = mrr10 = r5 = r20 = r50 = r100 = 0.0
    n = len(gold_uids)
    for g, row in zip(gold_uids, top_idx):
        ranked = uid_arr[row].tolist()
        if g in ranked:
            rk = ranked.index(g) + 1
            if rk == 1: mrr1 += 1.0
            if rk <= 5: mrr5 += 1.0 / rk; r5 += 1.0
            if rk <= 10: mrr10 += 1.0 / rk
            if rk <= 20: r20 += 1.0
            if rk <= 50: r50 += 1.0
            if rk <= 100: r100 += 1.0
    return {
        "MRR@1": round(mrr1 / n, 6),
        "MRR@5": round(mrr5 / n, 6),
        "MRR@10": round(mrr10 / n, 6),
        "R@5": round(r5 / n, 6),
        "R@20": round(r20 / n, 6),
        "R@50": round(r50 / n, 6),
        "R@100": round(r100 / n, 6),
    }


def run_worker(cfg_json: str):
    import random
    import shutil
    import numpy as np
    import pandas as pd
    import torch
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
    from sentence_transformers.training_args import BatchSamplers

    cfg = json.loads(cfg_json)
    exp_id = cfg["exp_id"]
    model_name = cfg["model_name"]
    q_pref = cfg["query_prefix"]
    d_pref = cfg["doc_prefix"]
    epochs = cfg["epochs"]
    lr = cfg["lr"]

    print(f"[{exp_id}] CUDA devices visible: {torch.cuda.device_count()} | {torch.cuda.get_device_name(0)}", flush=True)
    t0 = time.time()

    col = pd.read_pickle(DATA_DIR / "subtask4b_collection_data.pkl").reset_index(drop=True)
    col["cord_uid"] = col["cord_uid"].astype(str)
    for c in ["title", "abstract", "authors", "journal", "publish_time"]:
        col[c] = col[c].fillna("").astype(str)
    uids = col["cord_uid"].tolist()
    rich_docs = build_rich_docs(col)
    uid2doc = dict(zip(uids, rich_docs))

    train_df = pd.read_csv(DATA_DIR / "subtask4b_query_tweets_train.tsv", sep="\t", dtype=str)
    dev_df = pd.read_csv(DATA_DIR / "subtask4b_query_tweets_dev.tsv", sep="\t", dtype=str)
    test_df = pd.read_csv(DATA_DIR / "subtask4b_query_tweets_test.tsv", sep="\t", dtype=str)
    neg_map = json.loads((OUT_DIR / "train_bm25_negs.json").read_text())

    rng = random.Random(42)
    anchors, positives, neg1s, neg2s = [], [], [], []
    for i, r in enumerate(train_df.itertuples(index=False)):
        negs = neg_map[i]
        if len(negs) < 2:
            continue
        anchors.append(q_pref + clean_tweet(r.tweet_text))
        positives.append(d_pref + uid2doc[str(r.cord_uid)])
        neg1s.append(d_pref + uid2doc[negs[0]])
        neg2s.append(d_pref + uid2doc[rng.choice(negs[1:min(10, len(negs))])])

    train_ds = Dataset.from_dict({
        "anchor": anchors, "positive": positives, "negative_1": neg1s, "negative_2": neg2s,
    })

    model = SentenceTransformer(model_name, device="cuda")
    model.max_seq_length = 384

    loss = CachedMultipleNegativesRankingLoss(model=model, mini_batch_size=8, scale=20.0)

    save_dir = OUT_DIR / f"ckpt_{exp_id}"
    args = SentenceTransformerTrainingArguments(
        output_dir=str(save_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=64,
        learning_rate=lr,
        warmup_ratio=0.1,
        weight_decay=0.01,
        fp16=True,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=50,
        report_to="none",
        dataloader_num_workers=2,
        seed=42,
    )

    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train_ds, loss=loss)
    trainer.train()

    model.max_seq_length = 512
    all_docs = [d_pref + d for d in rich_docs]
    doc_emb = model.encode(
        all_docs, batch_size=32, normalize_embeddings=True,
        show_progress_bar=False, convert_to_numpy=True
    ).astype(np.float32)

    results = {}
    for split, sdf in [("dev", dev_df), ("test", test_df)]:
        q_texts = [q_pref + clean_tweet(q) for q in sdf["tweet_text"].fillna("").tolist()]
        q_emb = model.encode(
            q_texts, batch_size=64, normalize_embeddings=True,
            show_progress_bar=False, convert_to_numpy=True
        ).astype(np.float32)
        sim = q_emb @ doc_emb.T
        k = 200
        part = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        ps = np.take_along_axis(sim, part, axis=1)
        ord_ = np.argsort(-ps, axis=1)
        top_idx = np.take_along_axis(part, ord_, axis=1).astype(np.int32)
        top_scores = np.take_along_axis(ps, ord_, axis=1).astype(np.float32)

        np.savez_compressed(
            OUT_DIR / f"{exp_id}__{split}.npz",
            post_ids=sdf["post_id"].astype(str).values,
            top_idx=top_idx,
            top_scores=top_scores,
        )
        if split == "dev":
            m = eval_mrr(sdf["cord_uid"].astype(str).tolist(), top_idx, uids)
            results["dev"] = m
            print(f"[{exp_id}] DEV ({time.time()-t0:.1f}s): {m}", flush=True)

    shutil.rmtree(save_dir, ignore_errors=True)
    (OUT_DIR / f"metrics_{exp_id}.json").write_text(json.dumps(results, indent=2))
    print(f"[{exp_id}] FINISHED cleanly!", flush=True)


def main():
    ensure_pkgs()
    import pandas as pd
    import torch

    col = pd.read_pickle(DATA_DIR / "subtask4b_collection_data.pkl").reset_index(drop=True)
    col["cord_uid"] = col["cord_uid"].astype(str)
    for c in ["title", "abstract", "authors", "journal", "publish_time"]:
        col[c] = col[c].fillna("").astype(str)
    train_df = pd.read_csv(DATA_DIR / "subtask4b_query_tweets_train.tsv", sep="\t", dtype=str)

    print("Mining train-only BM25 hard negatives (6,946 train papers only)...", flush=True)
    neg_map = mine_train_only_hard_negatives(col, train_df, n_neg=15)
    neg_path = OUT_DIR / "train_bm25_negs.json"
    neg_path.write_text(json.dumps(neg_map))

    configs = [
        {
            "exp_id": "dense_e5_large_ft",
            "model_name": "intfloat/e5-large-v2",
            "query_prefix": "query: ",
            "doc_prefix": "passage: ",
            "epochs": 3,
            "lr": 1.5e-5,
        },
        {
            "exp_id": "dense_bge_large_ft",
            "model_name": "BAAI/bge-large-en-v1.5",
            "query_prefix": "Represent this sentence for searching relevant passages: ",
            "doc_prefix": "",
            "epochs": 3,
            "lr": 1.5e-5,
        },
    ]

    n_gpus = torch.cuda.device_count()
    print(f"Parent detected {n_gpus} GPU(s) (no parent CUDA tensors allocated).", flush=True)

    if n_gpus >= 2:
        procs = []
        for g, cfg in enumerate(configs):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(g)
            env["TOKENIZERS_PARALLELISM"] = "false"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            p = subprocess.Popen([sys.executable, __file__, "--worker", json.dumps(cfg)], env=env)
            procs.append(p)
        for p in procs:
            rc = p.wait()
            assert rc == 0, f"Worker exited with code {rc}"
    else:
        for cfg in configs:
            run_worker(json.dumps(cfg))

    neg_path.unlink(missing_ok=True)
    print("ALL FINE-TUNED BI-ENCODERS COMPLETED!", flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2])
    else:
        main()

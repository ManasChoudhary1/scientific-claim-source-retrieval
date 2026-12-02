"""Kaggle T4x2 Kernel 1: Qwen3-Embedding-4B zero-shot dense retrieval on CheckThat 2025 4b.

Uses BOTH T4 GPUs in parallel (1 replica per GPU, FP16) to encode all 7,718 CORD-19 papers +
dev (1,400) + test (1,446) + train (12,853) and saves top-200 .npz caches + dev/train metrics.
"""
import subprocess
import sys

def ensure_pkgs():
    try:
        import transformers
        parts = [int(x) for x in transformers.__version__.split(".")[:2]]
        need_tf = (parts[0] < 4) or (parts[0] == 4 and parts[1] < 51)
    except Exception:
        need_tf = True
    if need_tf:
        print("Upgrading transformers & accelerate for Qwen3 support...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51.0", "accelerate"])

ensure_pkgs()

import gc
import json
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

n_gpus = torch.cuda.device_count()
print("PyTorch:", torch.__version__, "CUDA GPUs:", n_gpus, flush=True)
for i in range(n_gpus):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)

DATA_DIR = Path("/kaggle/input/checkthat2025-4b-data")
if not DATA_DIR.exists():
    for root, dirs, files in os.walk("/kaggle/input"):
        if "subtask4b_collection_data.pkl" in files:
            DATA_DIR = Path(root)
            break
print("DATA_DIR:", DATA_DIR, flush=True)
OUT_DIR = Path("/kaggle/working")


def clean_tweet(text: str) -> str:
    text = re.sub(r"https?://\S+", " ", str(text))
    text = text.replace("#", " ")
    return re.sub(r"\s+", " ", text).strip()


def format_authors(authors: str, max_authors: int = 4) -> str:
    if not authors:
        return ""
    parts = [a.strip() for a in str(authors).split(";") if a.strip()]
    if len(parts) > max_authors:
        return "; ".join(parts[:max_authors]) + " et al."
    return "; ".join(parts)


def build_rich_docs(col: pd.DataFrame):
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


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def encode_shard(gpu_id, model, tokenizer, texts, batch_size=24, max_length=512):
    device = torch.device(f"cuda:{gpu_id}")
    order = np.argsort([len(t) for t in texts])
    inv_order = np.argsort(order)
    sorted_texts = [texts[i] for i in order]

    all_embs = []
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(sorted_texts), batch_size):
            batch = sorted_texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(**enc)
                emb = last_token_pool(out.last_hidden_state, enc["attention_mask"])
                emb = F.normalize(emb.float(), p=2, dim=1)
            all_embs.append(emb.cpu().numpy())
            if (start // batch_size) % 40 == 0:
                print(f"  [GPU {gpu_id}] {min(start + batch_size, len(sorted_texts))}/{len(sorted_texts)} ({time.time()-t0:.1f}s)", flush=True)
    return np.vstack(all_embs)[inv_order].astype(np.float32)


def encode_multi_gpu(models, tokenizer, texts, batch_size=24, max_length=512):
    if len(models) == 1:
        return encode_shard(0, models[0], tokenizer, texts, batch_size, max_length)
    mid = len(texts) // 2
    shards = [texts[:mid], texts[mid:]]
    with ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(encode_shard, 0, models[0], tokenizer, shards[0], batch_size, max_length)
        f1 = ex.submit(encode_shard, 1, models[1], tokenizer, shards[1], batch_size, max_length)
        return np.vstack([f0.result(), f1.result()])


def eval_mrr(gold_uids, top_idx, uids):
    uid_arr = np.asarray(uids)
    mrr1 = mrr5 = mrr10 = r5 = r20 = r50 = r100 = 0.0
    n = len(gold_uids)
    for g, row in zip(gold_uids, top_idx):
        ranked = uid_arr[row].tolist()
        if g in ranked:
            rk = ranked.index(g) + 1
            if rk == 1:
                mrr1 += 1.0
            if rk <= 5:
                mrr5 += 1.0 / rk
                r5 += 1.0
            if rk <= 10:
                mrr10 += 1.0 / rk
            if rk <= 20:
                r20 += 1.0
            if rk <= 50:
                r50 += 1.0
            if rk <= 100:
                r100 += 1.0
    return {
        "MRR@1": round(mrr1 / n, 6),
        "MRR@5": round(mrr5 / n, 6),
        "MRR@10": round(mrr10 / n, 6),
        "R@5": round(r5 / n, 6),
        "R@20": round(r20 / n, 6),
        "R@50": round(r50 / n, 6),
        "R@100": round(r100 / n, 6),
    }


def main():
    t_start = time.time()
    col = pd.read_pickle(DATA_DIR / "subtask4b_collection_data.pkl").reset_index(drop=True)
    col["cord_uid"] = col["cord_uid"].astype(str)
    for c in ["title", "abstract", "authors", "journal", "publish_time"]:
        col[c] = col[c].fillna("").astype(str)
    uids = col["cord_uid"].tolist()
    doc_texts = build_rich_docs(col)

    model_name = "Qwen/Qwen3-Embedding-4B"
    print(f"Loading {model_name} onto {min(n_gpus, 2)} GPU(s)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    models = []
    for g in range(min(n_gpus, 2)):
        m = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16).to(f"cuda:{g}")
        m.eval()
        models.append(m)

    print("Encoding 7,718 documents...", flush=True)
    doc_emb = encode_multi_gpu(models, tokenizer, doc_texts, batch_size=8, max_length=512)

    instruct = (
        "Instruct: Given a social media post implicitly referencing a scientific study, "
        "retrieve the matching scientific paper.\nQuery: "
    )

    summary = {}
    for split in ["dev", "test", "train"]:
        qdf = pd.read_csv(DATA_DIR / f"subtask4b_query_tweets_{split}.tsv", sep="\t", dtype=str)
        q_texts = [instruct + clean_tweet(q) for q in qdf["tweet_text"].fillna("").tolist()]
        print(f"Encoding {split} ({len(q_texts)} queries)...", flush=True)
        q_emb = encode_multi_gpu(models, tokenizer, q_texts, batch_size=24, max_length=256)
        sim = q_emb @ doc_emb.T
        k = 200
        part = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        ps = np.take_along_axis(sim, part, axis=1)
        ord_ = np.argsort(-ps, axis=1)
        top_idx = np.take_along_axis(part, ord_, axis=1).astype(np.int32)
        top_scores = np.take_along_axis(ps, ord_, axis=1).astype(np.float32)

        np.savez_compressed(
            OUT_DIR / f"dense_qwen3_4b_zs__{split}.npz",
            post_ids=qdf["post_id"].astype(str).values,
            top_idx=top_idx,
            top_scores=top_scores,
        )
        if "cord_uid" in qdf.columns:
            m = eval_mrr(qdf["cord_uid"].astype(str).tolist(), top_idx, uids)
            summary[split] = m
            print(f"[{split}] Qwen3-Embedding-4B metrics:", m, flush=True)

    (OUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"DONE in {time.time() - t_start:.1f}s!", summary, flush=True)


if __name__ == "__main__":
    main()

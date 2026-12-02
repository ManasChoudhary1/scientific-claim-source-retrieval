"""Kaggle T4x2 Kernel 3: SOTA 7B/8B Dense Retrievers (Qwen3-Embedding-8B + infly/inf-retriever-v1).

Both models run in FP16 across dual T4 GPUs (2x16GB VRAM) via device_map='auto'
with max_memory={0: '14GiB', 1: '14GiB'} and batch_doc=8 to prevent OOM.
Generates top-200 .npz caches for dev & test + metrics.json.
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
        print("Upgrading transformers & accelerate...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51.0", "accelerate"])


ensure_pkgs()

import gc
import json
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

print("PyTorch:", torch.__version__, "CUDA GPUs:", torch.cuda.device_count(), flush=True)
for i in range(torch.cuda.device_count()):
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


def encode_texts(model, tokenizer, texts, batch_size=8, max_length=512, eos_append=False):
    order = np.argsort([len(t) for t in texts])
    inv_order = np.argsort(order)
    sorted_texts = [texts[i] for i in order]

    all_embs = []
    first_device = next(model.parameters()).device
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(sorted_texts), batch_size):
            batch = sorted_texts[start : start + batch_size]
            if eos_append and tokenizer.eos_token:
                batch = [t if t.endswith(tokenizer.eos_token) else (t + tokenizer.eos_token) for t in batch]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(first_device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(**enc)
                emb = last_token_pool(out.last_hidden_state, enc["attention_mask"])
                emb = F.normalize(emb.float(), p=2, dim=1)
            all_embs.append(emb.cpu().numpy())
            if (start // batch_size) % 100 == 0:
                print(f"  Encoded {min(start + batch_size, len(sorted_texts))}/{len(sorted_texts)} ({time.time()-t0:.1f}s)", flush=True)
    return np.vstack(all_embs)[inv_order].astype(np.float32)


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


def run_model(exp_id, model_name, col, uids, doc_texts, splits, instruct, batch_doc=8, batch_q=32, eos_append=False):
    t0 = time.time()
    print(f"\n=== Running {exp_id} ({model_name}) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left", trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    n_gpus = torch.cuda.device_count()
    max_mem = {i: "12500MiB" for i in range(n_gpus)}
    model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        max_memory=max_mem,
        trust_remote_code=True,
    )
    model.eval()

    print(f"[{exp_id}] Encoding {len(doc_texts)} documents (batch_doc={batch_doc})...", flush=True)
    doc_emb = encode_texts(model, tokenizer, doc_texts, batch_size=batch_doc, max_length=512, eos_append=eos_append)

    res = {}
    for split in splits:
        qdf = pd.read_csv(DATA_DIR / f"subtask4b_query_tweets_{split}.tsv", sep="\t", dtype=str)
        q_texts = [instruct + clean_tweet(q) for q in qdf["tweet_text"].fillna("").tolist()]
        print(f"[{exp_id}] Encoding {split} ({len(q_texts)} queries)...", flush=True)
        q_emb = encode_texts(model, tokenizer, q_texts, batch_size=batch_q, max_length=256, eos_append=eos_append)
        sim = q_emb @ doc_emb.T
        k = 200
        part = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        ps = np.take_along_axis(sim, part, axis=1)
        ord_ = np.argsort(-ps, axis=1)
        top_idx = np.take_along_axis(part, ord_, axis=1).astype(np.int32)
        top_scores = np.take_along_axis(ps, ord_, axis=1).astype(np.float32)

        np.savez_compressed(
            OUT_DIR / f"{exp_id}__{split}.npz",
            post_ids=qdf["post_id"].astype(str).values,
            top_idx=top_idx,
            top_scores=top_scores,
        )
        if "cord_uid" in qdf.columns:
            m = eval_mrr(qdf["cord_uid"].astype(str).tolist(), top_idx, uids)
            res[split] = m
            print(f"[{exp_id} | {split}] ({time.time()-t0:.1f}s) {m}", flush=True)

    del model, doc_emb
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    col = pd.read_pickle(DATA_DIR / "subtask4b_collection_data.pkl").reset_index(drop=True)
    col["cord_uid"] = col["cord_uid"].astype(str)
    for c in ["title", "abstract", "authors", "journal", "publish_time"]:
        col[c] = col[c].fillna("").astype(str)
    uids = col["cord_uid"].tolist()
    doc_texts = build_rich_docs(col)

    instruct = (
        "Instruct: Given a social media post implicitly referencing a scientific study, "
        "retrieve the matching scientific paper.\nQuery: "
    )

    summary = {}
    summary["dense_qwen3_8b_zs"] = run_model(
        "dense_qwen3_8b_zs",
        "Qwen/Qwen3-Embedding-8B",
        col, uids, doc_texts,
        splits=["dev", "test"],
        instruct=instruct,
        batch_doc=4,
        batch_q=16,
        eos_append=False,
    )
    summary["dense_inf_7b_zs"] = run_model(
        "dense_inf_7b_zs",
        "infly/inf-retriever-v1",
        col, uids, doc_texts,
        splits=["dev", "test"],
        instruct=instruct,
        batch_doc=4,
        batch_q=16,
        eos_append=True,
    )

    (OUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    print("ALL DONE!", summary, flush=True)


if __name__ == "__main__":
    main()

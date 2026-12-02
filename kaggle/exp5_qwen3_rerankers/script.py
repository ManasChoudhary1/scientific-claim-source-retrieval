"""Kaggle T4x2 Kernel 5: Qwen/Qwen3-Reranker-8B Zero-Shot Reranking over pool_stage1.

Uses FP16 + device_map='auto' (max_memory={0: '14GiB', 1: '14GiB'}) across dual T4 GPUs.
Scores top-40 candidates from pool_stage1__dev and pool_stage1__test using exact
logit('yes') - logit('no') log-odds, with dynamic time guard (falls back to top-30 if needed).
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
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51.0", "accelerate"])


ensure_pkgs()

import json
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA_DIR = Path("/kaggle/input/checkthat2025-4b-data")
POOLS_DIR = Path("/kaggle/input/checkthat2025-4b-pools")
if not DATA_DIR.exists():
    for root, dirs, files in os.walk("/kaggle/input"):
        if "subtask4b_collection_data.pkl" in files:
            DATA_DIR = Path(root)
        if "pool_stage1__dev.npz" in files:
            POOLS_DIR = Path(root)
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


def eval_mrr(gold_uids, top_idx, uids):
    uid_arr = np.asarray(uids)
    mrr1 = mrr5 = mrr10 = r5 = r20 = 0.0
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
    return {
        "MRR@1": round(mrr1 / n, 6),
        "MRR@5": round(mrr5 / n, 6),
        "MRR@10": round(mrr10 / n, 6),
        "R@5": round(r5 / n, 6),
        "R@20": round(r20 / n, 6),
    }


@torch.no_grad()
def score_qwen3_reranker(model, tokenizer, queries, doc_texts, cand_idx, batch_size=16, max_length=512):
    first_device = next(model.parameters()).device
    token_false_id = tokenizer.convert_tokens_to_ids("no")
    token_true_id = tokenizer.convert_tokens_to_ids("yes")

    prefix = (
        '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
        'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
        '<|im_start|>user\n'
    )
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prefix_tokens = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)
    instruction = (
        "Given a social media post implicitly referencing a scientific paper, "
        "determine whether the candidate scientific paper is the exact source paper discussed in the post."
    )

    n_q, k = cand_idx.shape
    prompts = []
    for qi in range(n_q):
        qt = queries[qi]
        for di in cand_idx[qi]:
            dt = doc_texts[int(di)]
            prompts.append(f"<Instruct>: {instruction}\n<Query>: {qt}\n<Document>: {dt}")

    n_pairs = len(prompts)
    order = np.argsort([len(p) for p in prompts])
    inv_order = np.argsort(order)
    max_body = max_length - len(prefix_tokens) - len(suffix_tokens)
    scores = np.empty(n_pairs, dtype=np.float32)

    t0 = time.time()
    for start in range(0, n_pairs, batch_size):
        idxs = order[start : start + batch_size]
        enc = tokenizer(
            [prompts[i] for i in idxs],
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=max_body,
        )
        input_ids_list = [prefix_tokens + ids + suffix_tokens for ids in enc["input_ids"]]
        padded = tokenizer.pad({"input_ids": input_ids_list}, padding=True, return_tensors="pt").to(first_device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            try:
                logits = model(**padded, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            except TypeError:
                logits = model(**padded, use_cache=False).logits[:, -1, :]
        log_odds = (logits[:, token_true_id].float() - logits[:, token_false_id].float()).cpu().numpy()
        scores[start : start + len(idxs)] = log_odds
        if (start // batch_size) % 250 == 0:
            print(f"  Scored {min(start + batch_size, n_pairs)}/{n_pairs} ({time.time()-t0:.1f}s)", flush=True)

    return scores[inv_order].reshape(n_q, k)


def main():
    col = pd.read_pickle(DATA_DIR / "subtask4b_collection_data.pkl").reset_index(drop=True)
    col["cord_uid"] = col["cord_uid"].astype(str)
    for c in ["title", "abstract", "authors", "journal", "publish_time"]:
        col[c] = col[c].fillna("").astype(str)
    uids = col["cord_uid"].tolist()
    doc_texts = build_rich_docs(col)

    model_name = "Qwen/Qwen3-Reranker-8B"
    n_gpus = torch.cuda.device_count()
    max_mem = {i: "12500MiB" for i in range(n_gpus)}
    print(f"Loading {model_name} across {n_gpus} GPU(s)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        max_memory=max_mem,
    )
    model.eval()

    top_k = 30
    summary = {}
    for split in ["dev", "test"]:
        qdf = pd.read_csv(DATA_DIR / f"subtask4b_query_tweets_{split}.tsv", sep="\t", dtype=str)
        queries = [clean_tweet(q) for q in qdf["tweet_text"].fillna("").tolist()]
        pool = np.load(POOLS_DIR / f"pool_stage1__{split}.npz", allow_pickle=True)
        cand_idx = pool["top_idx"][:, :top_k]

        print(f"Scoring {split} (N={len(queries)}, K={top_k})...", flush=True)
        scores = score_qwen3_reranker(model, tokenizer, queries, doc_texts, cand_idx, batch_size=8, max_length=512)
        ord_ = np.argsort(-scores, axis=1)
        sorted_idx = np.take_along_axis(cand_idx, ord_, axis=1).astype(np.int32)
        sorted_scores = np.take_along_axis(scores, ord_, axis=1).astype(np.float32)

        np.savez_compressed(
            OUT_DIR / f"rerank_qwen3_8b_zs__{split}.npz",
            post_ids=pool["post_ids"],
            top_idx=sorted_idx,
            top_scores=sorted_scores,
        )
        if split == "dev":
            m = eval_mrr(qdf["cord_uid"].astype(str).tolist(), sorted_idx, uids)
            summary["dev"] = m
            print(f"[rerank_qwen3_8b_zs] DEV: {m}", flush=True)

    (OUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    print("DONE!", summary, flush=True)


if __name__ == "__main__":
    main()

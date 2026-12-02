"""Kaggle T4x2 Kernel 6: LoRA Listwise InfoNCE Fine-Tuning of Qwen/Qwen3-Reranker-4B.

Trains Qwen3-Reranker-4B with LoRA (r=16, alpha=32) using exact yes/no log-odds
and Listwise InfoNCE over G=6 (1 pos + 5 train-only hard negatives).
Sharded in FP16 with device_map='auto' and gradient checkpointing across T4x2.
"""
import subprocess
import sys


def ensure_pkgs():
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", "-U",
        "transformers>=4.51.0", "accelerate", "peft>=0.14.0",
    ])


ensure_pkgs()

import gc
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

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


def build_train_neg_pools(train_df, col, miner_files, max_pool=40):
    uid2idx = {u: i for i, u in enumerate(col["cord_uid"].tolist())}
    gold_indices = [uid2idx[u] for u in train_df["cord_uid"].astype(str).tolist()]
    train_doc_set = set(gold_indices)
    caches = [np.load(POOLS_DIR / f)["top_idx"] for f in miner_files if (POOLS_DIR / f).exists()]
    pools = []
    for qi, gold in enumerate(gold_indices):
        seen = {gold}
        negs = []
        max_k = max(c.shape[1] for c in caches)
        for rk in range(max_k):
            for c in caches:
                if rk < c.shape[1]:
                    d = int(c[qi, rk])
                    if d in train_doc_set and d not in seen:
                        seen.add(d)
                        negs.append(d)
                        if len(negs) >= max_pool:
                            break
            if len(negs) >= max_pool:
                break
        pools.append(negs)
    return gold_indices, pools


class ListwisePromptDataset(Dataset):
    def __init__(self, queries, gold_indices, neg_pools, doc_texts, group_size=6, seed=42):
        self.queries = queries
        self.gold_indices = gold_indices
        self.neg_pools = neg_pools
        self.doc_texts = doc_texts
        self.group_size = group_size
        self.rng = random.Random(seed)
        self.all_train_docs = list(set(gold_indices))

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        q = self.queries[idx]
        pos = self.gold_indices[idx]
        pool = self.neg_pools[idx]
        n_neg = self.group_size - 1
        top_h = pool[: min(8, len(pool))]
        mid_h = pool[min(8, len(pool)) : min(30, len(pool))]
        negs = []
        if top_h:
            negs.extend(self.rng.sample(top_h, min(3, len(top_h))))
        rem = n_neg - len(negs)
        avail = [d for d in mid_h if d not in negs]
        if avail and rem > 0:
            negs.extend(self.rng.sample(avail, min(rem, len(avail))))
        while len(negs) < n_neg:
            d = self.rng.choice(self.all_train_docs)
            if d != pos and d not in negs:
                negs.append(d)
        docs = [self.doc_texts[pos]] + [self.doc_texts[d] for d in negs[:n_neg]]
        return q, docs


def main():
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    col = pd.read_pickle(DATA_DIR / "subtask4b_collection_data.pkl").reset_index(drop=True)
    col["cord_uid"] = col["cord_uid"].astype(str)
    for c in ["title", "abstract", "authors", "journal", "publish_time"]:
        col[c] = col[c].fillna("").astype(str)
    uids = col["cord_uid"].tolist()
    doc_texts = build_rich_docs(col)

    train_df = pd.read_csv(DATA_DIR / "subtask4b_query_tweets_train.tsv", sep="\t", dtype=str)
    dev_df = pd.read_csv(DATA_DIR / "subtask4b_query_tweets_dev.tsv", sep="\t", dtype=str)
    test_df = pd.read_csv(DATA_DIR / "subtask4b_query_tweets_test.tsv", sep="\t", dtype=str)

    train_q = [clean_tweet(q) for q in train_df["tweet_text"].fillna("").tolist()]
    dev_q = [clean_tweet(q) for q in dev_df["tweet_text"].fillna("").tolist()]
    test_q = [clean_tweet(q) for q in test_df["tweet_text"].fillna("").tolist()]

    gold_indices, neg_pools = build_train_neg_pools(
        train_df, col, ["dense_qwen3_4b_zs__train.npz", "lex_hybrid__train.npz"], max_pool=40
    )

    model_name = "Qwen/Qwen3-Reranker-4B"
    n_gpus = torch.cuda.device_count()
    max_mem = {i: "12500MiB" for i in range(n_gpus)}
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto", max_memory=max_mem
    )
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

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

    def format_pair(qt, dt):
        return f"<Instruct>: {instruction}\n<Query>: {qt}\n<Document>: {dt}"

    def tokenize_prompts(prompts, max_len):
        max_body = max_len - len(prefix_tokens) - len(suffix_tokens)
        enc = tokenizer(
            prompts, padding=False, truncation="longest_first",
            return_attention_mask=False, max_length=max_body,
        )
        ids_list = [prefix_tokens + ids + suffix_tokens for ids in enc["input_ids"]]
        return tokenizer.pad({"input_ids": ids_list}, padding=True, return_tensors="pt")

    group_size = 6
    ds = ListwisePromptDataset(train_q, gold_indices, neg_pools, doc_texts, group_size=group_size, seed=42)

    def collate_fn(batch):
        prompts = []
        for q, docs in batch:
            for d in docs:
                prompts.append(format_pair(q, d))
        return tokenize_prompts(prompts, max_len=384), len(batch)

    loader = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=collate_fn, num_workers=0)
    grad_accum = 16
    epochs = 1
    total_steps = math.ceil(len(loader) / grad_accum) * epochs
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.08 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda")
    first_device = next(model.parameters()).device

    print(f"Training LoRA Qwen3-Reranker-4B | G={group_size} steps={total_steps}...", flush=True)
    model.train()
    t0 = time.time()
    running_loss = 0.0
    optimizer.zero_grad()

    for step, (enc, bsz) in enumerate(loader, start=1):
        enc = {k: v.to(first_device) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.float16):
            try:
                logits = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            except TypeError:
                logits = model(**enc, use_cache=False).logits[:, -1, :]
            scores = (logits[:, token_true_id].float() - logits[:, token_false_id].float()).view(bsz, group_size)
            targets = torch.zeros(bsz, dtype=torch.long, device=scores.device)
            loss = F.cross_entropy(scores, targets) / grad_accum
        scaler.scale(loss).backward()
        running_loss += loss.item() * grad_accum

        if step % grad_accum == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        if step % 800 == 0:
            print(f"  Step {step}/{len(loader)} | loss={running_loss/step:.4f} ({time.time()-t0:.0f}s)", flush=True)

    # Evaluate on dev & test top-35
    model.eval()
    top_k = 35

    @torch.no_grad()
    def eval_split(split_name, queries):
        pool = np.load(POOLS_DIR / f"pool_stage1__{split_name}.npz", allow_pickle=True)
        cand_idx = pool["top_idx"][:, :top_k]
        prompts = [format_pair(queries[qi], doc_texts[int(di)]) for qi in range(len(queries)) for di in cand_idx[qi]]
        order = np.argsort([len(p) for p in prompts])
        inv_order = np.argsort(order)
        scores_arr = np.empty(len(prompts), dtype=np.float32)
        bs = 24
        for st in range(0, len(prompts), bs):
            idxs = order[st : st + bs]
            enc = tokenize_prompts([prompts[i] for i in idxs], max_len=512).to(first_device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                try:
                    lg = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                except TypeError:
                    lg = model(**enc, use_cache=False).logits[:, -1, :]
            sc = (lg[:, token_true_id].float() - lg[:, token_false_id].float()).cpu().numpy()
            scores_arr[st : st + len(idxs)] = sc
        sc_mat = scores_arr[inv_order].reshape(len(queries), top_k)
        ord_ = np.argsort(-sc_mat, axis=1)
        sorted_idx = np.take_along_axis(cand_idx, ord_, axis=1).astype(np.int32)
        sorted_sc = np.take_along_axis(sc_mat, ord_, axis=1).astype(np.float32)
        np.savez_compressed(
            OUT_DIR / f"rerank_qwen3_4b_ft_lora__{split_name}.npz",
            post_ids=pool["post_ids"],
            top_idx=sorted_idx,
            top_scores=sorted_sc,
        )
        return sorted_idx

    dev_sorted = eval_split("dev", dev_q)
    m = eval_mrr(dev_df["cord_uid"].astype(str).tolist(), dev_sorted, uids)
    print(f"[rerank_qwen3_4b_ft_lora] DEV: {m}", flush=True)
    eval_split("test", test_q)
    (OUT_DIR / "metrics.json").write_text(json.dumps({"dev": m}, indent=2))
    print("DONE!", flush=True)


if __name__ == "__main__":
    main()

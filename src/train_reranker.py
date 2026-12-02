"""Listwise Cross-Encoder fine-tuning (InfoNCE / Cross-Entropy over 1 pos + K train-only hard negatives).

Strict anti-leakage protocol:
- Hard negatives are drawn ONLY from the 6,946 train-set papers (never the 772 dev papers)
  so the reranker cannot learn negative memorization bias against dev papers.
- Validates on dev candidate pool after every epoch and saves the best checkpoint by dev MRR@5.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from src.utils import (
    EXP_DIR,
    PRED_DIR,
    ROOT_DIR,
    build_doc_texts,
    clean_tweet,
    evaluate_rankings,
    load_collection,
    load_queries,
    load_topk_cache,
    log_experiment,
    save_predictions,
    save_topk_cache,
)

MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


class ListwiseTrainDataset(Dataset):
    """Yields (query, [pos_doc, neg_1, ..., neg_{G-1}]) groups for listwise InfoNCE training."""

    def __init__(
        self,
        queries: List[str],
        gold_indices: List[int],
        hard_neg_pools: List[List[int]],
        doc_texts: List[str],
        group_size: int = 8,
        seed: int = 42,
    ):
        self.queries = queries
        self.gold_indices = gold_indices
        self.hard_neg_pools = hard_neg_pools
        self.doc_texts = doc_texts
        self.group_size = group_size
        self.rng = random.Random(seed)
        self.all_train_docs = list(set(gold_indices))

    def __len__(self) -> int:
        return len(self.queries)

    def __getitem__(self, idx: int) -> Tuple[str, List[str]]:
        q = self.queries[idx]
        pos = self.gold_indices[idx]
        pool = self.hard_neg_pools[idx]
        n_neg = self.group_size - 1

        # Mix top hardest negatives + medium hard negatives for strong gradient & generalization
        top_half = pool[: min(10, len(pool))]
        mid_half = pool[min(10, len(pool)) : min(40, len(pool))]

        negs: List[int] = []
        k_top = min(len(top_half), max(2, n_neg // 2))
        if top_half:
            negs.extend(self.rng.sample(top_half, k_top))
        rem = n_neg - len(negs)
        avail_mid = [d for d in mid_half if d not in negs]
        if avail_mid and rem > 0:
            negs.extend(self.rng.sample(avail_mid, min(rem, len(avail_mid))))
        while len(negs) < n_neg:
            d = self.rng.choice(self.all_train_docs)
            if d != pos and d not in negs:
                negs.append(d)

        docs = [self.doc_texts[pos]] + [self.doc_texts[d] for d in negs[:n_neg]]
        return q, docs


def build_train_neg_pools(
    train_df,
    col,
    miner_names: List[str],
    max_pool: int = 50,
) -> Tuple[List[int], List[List[int]]]:
    """Build train-only hard negative pools strictly excluding the 772 dev-only papers."""
    uid2idx = {u: i for i, u in enumerate(col["cord_uid"].tolist())}
    gold_indices = [uid2idx[u] for u in train_df["cord_uid"].tolist()]
    train_doc_set = set(gold_indices)

    caches = [load_topk_cache(m, "train")[1] for m in miner_names]
    pools: List[List[int]] = []
    for qi, gold in enumerate(gold_indices):
        seen = {gold}
        negs: List[int] = []
        # Interleave ranks across miners for diverse hard negatives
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


@torch.no_grad()
def evaluate_model_on_pool(
    model,
    tokenizer,
    queries: List[str],
    doc_texts: List[str],
    cand_idx: np.ndarray,
    batch_size: int = 64,
    max_length: int = 512,
    dtype=torch.bfloat16,
) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    n_q, k = cand_idx.shape
    flat_q, flat_d = [], []
    for qi in range(n_q):
        qt = queries[qi]
        for di in cand_idx[qi]:
            flat_q.append(qt)
            flat_d.append(doc_texts[int(di)])

    n_pairs = len(flat_q)
    order = np.argsort([len(flat_q[i]) + len(flat_d[i]) for i in range(n_pairs)])
    inv_order = np.argsort(order)
    scores = np.empty(n_pairs, dtype=np.float32)

    for start in range(0, n_pairs, batch_size):
        idxs = order[start : start + batch_size]
        enc = tokenizer(
            [flat_q[i] for i in idxs],
            [flat_d[i] for i in idxs],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", dtype=dtype):
            logits = model(**enc).logits.squeeze(-1)
        scores[start : start + len(idxs)] = logits.float().cpu().numpy()

    return scores[inv_order].reshape(n_q, k)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_id", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--miners", nargs="+", default=["lex_hybrid"])
    parser.add_argument("--eval_pool", required=True)
    parser.add_argument("--eval_top_k", type=int, default=50)
    parser.add_argument("--val_top_k", type=int, default=35)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=2, help="Queries per step (effective pairs = batch_size * group_size)")
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--eval_max_length", type=int, default=512)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--doc_mode", default="rich")
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--no_grad_ckpt", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    col = load_collection()
    uids = col["cord_uid"].tolist()
    uid_arr = np.asarray(uids)
    doc_texts = build_doc_texts(col, mode=args.doc_mode)

    train_df = load_queries("train")
    dev_df = load_queries("dev")
    test_df = load_queries("test")

    train_queries = [clean_tweet(q) for q in train_df["tweet_text"].tolist()]
    dev_queries = [clean_tweet(q) for q in dev_df["tweet_text"].tolist()]
    test_queries = [clean_tweet(q) for q in test_df["tweet_text"].tolist()]

    print(f"Building train-only hard negative pools from miners={args.miners}...")
    gold_indices, neg_pools = build_train_neg_pools(train_df, col, args.miners, max_pool=50)

    dev_pids, dev_pool_idx, _ = load_topk_cache(args.eval_pool, "dev")
    dev_val_idx = dev_pool_idx[:, : args.val_top_k]
    dev_cand_idx = dev_pool_idx[:, : args.eval_top_k]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    load_kwargs = {"num_labels": 1, "ignore_mismatched_sizes": True, "trust_remote_code": True}
    if args.use_lora:
        load_kwargs["torch_dtype"] = dtype
    model = AutoModelForSequenceClassification.from_pretrained(args.model, **load_kwargs)
    if not args.no_grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    if args.use_lora:
        mod_names = {n.split(".")[-1] for n, _ in model.named_modules()}
        if "query_proj" in mod_names:
            targets = [m for m in ["query_proj", "key_proj", "value_proj", "dense"] if m in mod_names]
        elif "q_proj" in mod_names:
            targets = [m for m in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"] if m in mod_names]
        else:
            targets = [m for m in ["query", "key", "value", "dense"] if m in mod_names]
        save_mods = [m for m in ["classifier", "pooler", "score"] if m in mod_names]
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=targets,
            modules_to_save=save_mods if save_mods else None,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    model.to(device)

    ds = ListwiseTrainDataset(
        train_queries, gold_indices, neg_pools, doc_texts,
        group_size=args.group_size, seed=args.seed,
    )

    def collate_fn(batch):
        flat_q, flat_d = [], []
        for q, docs in batch:
            for d in docs:
                flat_q.append(q)
                flat_d.append(d)
        enc = tokenizer(
            flat_q, flat_d,
            padding=True, truncation=True, max_length=args.max_length, return_tensors="pt",
        )
        return enc, len(batch)

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
    total_steps = math.ceil(len(loader) / args.grad_accum) * args.epochs

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16 and not args.use_lora))

    save_dir = MODELS_DIR / args.exp_id
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = (save_dir / "adapter") if args.use_lora else save_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_mrr5 = -1.0
    best_dev_scores = None
    best_metrics = None

    print(
        f"Training {args.exp_id} ({args.model}) | epochs={args.epochs} G={args.group_size} "
        f"eff_bs={args.batch_size * args.grad_accum} steps={total_steps} dtype={dtype}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        optimizer.zero_grad()

        for step, (enc, bsz) in enumerate(loader, start=1):
            enc = {k: v.to(device) for k, v in enc.items()}
            targets = torch.zeros(bsz, dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=dtype):
                logits = model(**enc).logits.squeeze(-1).view(bsz, args.group_size)
                loss = F.cross_entropy(logits, targets) / args.grad_accum

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running_loss += loss.item() * args.grad_accum

            if step % args.grad_accum == 0 or step == len(loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step % 200 == 0:
                print(
                    f"  Epoch {epoch} step {step}/{len(loader)} | loss={running_loss/step:.4f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

        if args.epochs == 1:
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            print(f"Epoch 1 training complete ({time.time()-t0:.1f}s) | loss={running_loss/len(loader):.4f} -> saved {ckpt_dir}", flush=True)
        else:
            # Evaluate on dev val pool
            dev_scores = evaluate_model_on_pool(
                model, tokenizer, dev_queries, doc_texts, dev_val_idx,
                batch_size=args.eval_batch_size, max_length=args.eval_max_length, dtype=dtype,
            )
            ord_ = np.argsort(-dev_scores, axis=1)
            sorted_idx = np.take_along_axis(dev_val_idx, ord_, axis=1)
            rankings = [uid_arr[row].tolist() for row in sorted_idx]
            metrics = evaluate_rankings(dev_df["cord_uid"].tolist(), rankings)
            print(
                f"Epoch {epoch} DEV@{args.val_top_k} ({time.time()-t0:.1f}s) | loss={running_loss/len(loader):.4f} "
                f"| MRR@1={metrics['MRR@1']:.4f} MRR@5={metrics['MRR@5']:.4f} R@5={metrics['R@5']:.4f}",
                flush=True,
            )
            if metrics["MRR@5"] > best_mrr5:
                best_mrr5 = metrics["MRR@5"]
                model.save_pretrained(ckpt_dir)
                tokenizer.save_pretrained(ckpt_dir)
                print(f"  -> New BEST checkpoint saved (MRR@5={best_mrr5:.4f})", flush=True)

    # Load best checkpoint and score full eval_top_k on dev & test
    print(f"Scoring dev & test top-{args.eval_top_k} with best checkpoint ({ckpt_dir})...", flush=True)
    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    if args.use_lora:
        base_m = AutoModelForSequenceClassification.from_pretrained(
            args.model, num_labels=1, ignore_mismatched_sizes=True, torch_dtype=dtype, trust_remote_code=True
        )
        best_model = PeftModel.from_pretrained(base_m, ckpt_dir).merge_and_unload()
        best_model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        best_model = best_model.to(device)
    else:
        best_model = AutoModelForSequenceClassification.from_pretrained(
            ckpt_dir, torch_dtype=dtype, trust_remote_code=True
        ).to(device)
    best_dev_scores = evaluate_model_on_pool(
        best_model, tokenizer, dev_queries, doc_texts, dev_cand_idx,
        batch_size=args.eval_batch_size, max_length=args.eval_max_length, dtype=dtype,
    )
    ord_ = np.argsort(-best_dev_scores, axis=1)
    sorted_dev_idx = np.take_along_axis(dev_cand_idx, ord_, axis=1)
    sorted_dev_scores = np.take_along_axis(best_dev_scores, ord_, axis=1)
    dev_rankings = [uid_arr[r].tolist() for r in sorted_dev_idx]
    best_metrics = evaluate_rankings(dev_df["cord_uid"].tolist(), dev_rankings)
    print(
        f"FINAL BEST [{args.exp_id}] DEV@{args.eval_top_k} | MRR@1={best_metrics['MRR@1']:.4f} "
        f"MRR@5={best_metrics['MRR@5']:.4f} R@5={best_metrics['R@5']:.4f} R@20={best_metrics['R@20']:.4f}",
        flush=True,
    )
    save_topk_cache(args.exp_id, "dev", dev_pids, sorted_dev_idx, sorted_dev_scores)
    save_predictions(dev_pids.tolist(), dev_rankings, PRED_DIR / f"dev_{args.exp_id}.tsv")
    log_experiment(
        exp_id=args.exp_id,
        stage="rerank_ft",
        description=f"Listwise FT {args.model} (G={args.group_size}, miners={args.miners}) on {args.eval_pool}@{args.eval_top_k}",
        metrics=best_metrics,
        config=vars(args),
        split="dev",
    )

    test_pids, test_pool_idx, _ = load_topk_cache(args.eval_pool, "test")
    test_cand_idx = test_pool_idx[:, : args.eval_top_k]
    test_scores = evaluate_model_on_pool(
        best_model, tokenizer, test_queries, doc_texts, test_cand_idx,
        batch_size=args.eval_batch_size, max_length=args.eval_max_length, dtype=dtype,
    )
    ord_t = np.argsort(-test_scores, axis=1)
    save_topk_cache(
        args.exp_id,
        "test",
        test_pids,
        np.take_along_axis(test_cand_idx, ord_t, axis=1),
        np.take_along_axis(test_scores, ord_t, axis=1),
    )
    print(f"DONE {args.exp_id}! Final DEV@{args.eval_top_k} MRR@5={best_metrics['MRR@5']:.4f}", flush=True)


if __name__ == "__main__":
    main()

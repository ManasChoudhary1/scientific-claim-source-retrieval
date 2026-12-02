"""Local GPU fine-tuning of Bi-Encoders (supports full fine-tuning or LoRA for Qwen3-Embedding-0.6B).

Strict anti-leakage design:
- Hard negatives are mined strictly from the 6,946 TRAIN-ONLY papers (never the 772 dev papers).
- Uses InfoNCE (MultipleNegativesRankingLoss) with in-batch negatives + explicit hard negatives.
- Evaluates on full 7,718-paper dev collection after each epoch and keeps best checkpoint.
"""
from __future__ import annotations

import argparse
import gc
import math
import random
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from src.utils import (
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
    scores_to_rankings,
)

MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def pool_hidden(last_hidden: torch.Tensor, attention_mask: torch.Tensor, pool_type: str) -> torch.Tensor:
    if pool_type == "last":
        left_pad = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_pad:
            emb = last_hidden[:, -1]
        else:
            seq_len = attention_mask.sum(dim=1) - 1
            emb = last_hidden[torch.arange(last_hidden.shape[0], device=last_hidden.device), seq_len]
    elif pool_type == "cls":
        emb = last_hidden[:, 0]
    elif pool_type == "mean":
        mask = attention_mask.unsqueeze(-1).float()
        emb = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
    else:
        raise ValueError(f"Unknown pool_type: {pool_type}")
    return F.normalize(emb.float(), p=2, dim=-1)


class TripletTrainDataset(Dataset):
    def __init__(self, queries, gold_idx, neg_pools, doc_texts, n_hard=2, seed=42):
        self.queries = queries
        self.gold_idx = gold_idx
        self.neg_pools = neg_pools
        self.doc_texts = doc_texts
        self.n_hard = n_hard
        self.rng = random.Random(seed)
        self.all_train_docs = list(set(gold_idx))

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        q = self.queries[idx]
        pos = self.gold_idx[idx]
        pool = self.neg_pools[idx]
        negs = []
        if pool:
            negs.append(pool[0])
            rest = pool[1 : min(15, len(pool))]
            if rest and len(negs) < self.n_hard:
                negs.extend(self.rng.sample(rest, min(self.n_hard - len(negs), len(rest))))
        while len(negs) < self.n_hard:
            d = self.rng.choice(self.all_train_docs)
            if d != pos and d not in negs:
                negs.append(d)
        return q, self.doc_texts[pos], [self.doc_texts[d] for d in negs[: self.n_hard]]


def build_train_neg_pools(train_df, col, miner_names: List[str], max_pool: int = 30):
    uid2idx = {u: i for i, u in enumerate(col["cord_uid"].tolist())}
    gold_idx = [uid2idx[u] for u in train_df["cord_uid"].tolist()]
    train_doc_set = set(gold_idx)

    caches = [load_topk_cache(m, "train")[1] for m in miner_names]
    pools = []
    for qi, gold in enumerate(gold_idx):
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
    return gold_idx, pools


@torch.no_grad()
def encode_all(model, tokenizer, texts, pool_type, batch_size=32, max_length=512, dtype=torch.bfloat16):
    model.eval()
    device = next(model.parameters()).device
    order = np.argsort([len(t) for t in texts])
    inv_order = np.argsort(order)
    sorted_texts = [texts[i] for i in order]

    embs = []
    for start in range(0, len(sorted_texts), batch_size):
        batch = sorted_texts[start : start + batch_size]
        enc = tokenizer(
            batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        ).to(device)
        with torch.amp.autocast("cuda", dtype=dtype):
            out = model(**enc)
            e = pool_hidden(out.last_hidden_state, enc["attention_mask"], pool_type)
        embs.append(e.cpu().numpy())
    return np.vstack(embs)[inv_order].astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_id", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--pool_type", default="last", choices=["last", "cls", "mean"])
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--miners", nargs="+", default=["lex_hybrid"])
    parser.add_argument("--query_prefix", default="Instruct: Given a social media post implicitly referencing a scientific study, retrieve the matching scientific paper.\nQuery: ")
    parser.add_argument("--doc_prefix", default="")
    parser.add_argument("--doc_mode", default="rich")
    parser.add_argument("--n_hard", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--scale", type=float, default=20.0)
    parser.add_argument("--max_doc_len", type=int, default=384)
    parser.add_argument("--max_q_len", type=int, default=128)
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
    doc_texts = [args.doc_prefix + t for t in build_doc_texts(col, mode=args.doc_mode)]

    train_df = load_queries("train")
    dev_df = load_queries("dev")
    test_df = load_queries("test")

    train_q = [args.query_prefix + clean_tweet(q) for q in train_df["tweet_text"].tolist()]
    dev_q = [args.query_prefix + clean_tweet(q) for q in dev_df["tweet_text"].tolist()]
    test_q = [args.query_prefix + clean_tweet(q) for q in test_df["tweet_text"].tolist()]

    print(f"Building train-only hard negatives from {args.miners}...")
    gold_idx, neg_pools = build_train_neg_pools(train_df, col, args.miners, max_pool=30)

    padding_side = "left" if args.pool_type == "last" else "right"
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side=padding_side, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModel.from_pretrained(args.model, torch_dtype=dtype, trust_remote_code=True)
    if not args.no_grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    if args.use_lora:
        mod_names = {n.split(".")[-1] for n, _ in model.named_modules()}
        if "q_proj" in mod_names:
            targets = [m for m in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"] if m in mod_names]
        elif "query_proj" in mod_names:
            targets = [m for m in ["query_proj", "key_proj", "value_proj", "dense"] if m in mod_names]
        else:
            targets = [m for m in ["query", "key", "value", "dense"] if m in mod_names]
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=targets,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    model.to(device)

    ds = TripletTrainDataset(train_q, gold_idx, neg_pools, doc_texts, n_hard=args.n_hard, seed=args.seed)

    def collate_fn(batch):
        qs = [b[0] for b in batch]
        pos_ds = [b[1] for b in batch]
        neg_ds = [d for b in batch for d in b[2]]
        return qs, pos_ds, neg_ds

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, drop_last=True)
    total_steps = math.ceil(len(loader) / args.grad_accum) * args.epochs
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    save_dir = MODELS_DIR / args.exp_id
    save_dir.mkdir(parents=True, exist_ok=True)
    best_mrr5 = -1.0
    best_metrics = None
    best_dev_top = None

    print(f"Training {args.exp_id} ({args.model}, lora={args.use_lora}) for {args.epochs} epochs...", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        optimizer.zero_grad()

        for step, (qs, pos_ds, neg_ds) in enumerate(loader, start=1):
            all_docs = pos_ds + neg_ds
            q_enc = tokenizer(qs, padding=True, truncation=True, max_length=args.max_q_len, return_tensors="pt").to(device)
            d_enc = tokenizer(all_docs, padding=True, truncation=True, max_length=args.max_doc_len, return_tensors="pt").to(device)

            with torch.amp.autocast("cuda", dtype=dtype):
                q_emb = pool_hidden(model(**q_enc).last_hidden_state, q_enc["attention_mask"], args.pool_type)
                d_emb = pool_hidden(model(**d_enc).last_hidden_state, d_enc["attention_mask"], args.pool_type)
                # (B, B + B*n_hard): diagonal i is the positive for query i
                logits = (q_emb @ d_emb.T) * args.scale
                targets = torch.arange(len(qs), device=device)
                loss = F.cross_entropy(logits, targets) / args.grad_accum

            loss.backward()
            running_loss += loss.item() * args.grad_accum

            if step % args.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step % 100 == 0:
                print(f"  Epoch {epoch} step {step}/{len(loader)} | loss={running_loss/step:.4f} ({time.time()-t0:.1f}s)", flush=True)

        # Full corpus dev evaluation
        doc_emb = encode_all(model, tokenizer, doc_texts, args.pool_type, batch_size=24, max_length=512, dtype=dtype)
        dev_emb = encode_all(model, tokenizer, dev_q, args.pool_type, batch_size=48, max_length=256, dtype=dtype)
        sim = dev_emb @ doc_emb.T
        rankings, top_idx, top_scores = scores_to_rankings(sim, uids, top_k=200)
        metrics = evaluate_rankings(dev_df["cord_uid"].tolist(), rankings)
        print(
            f"Epoch {epoch} DEV ({time.time()-t0:.1f}s) | loss={running_loss/len(loader):.4f} | "
            f"MRR@1={metrics['MRR@1']:.4f} MRR@5={metrics['MRR@5']:.4f} R@20={metrics['R@20']:.4f} R@50={metrics['R@50']:.4f} R@100={metrics['R@100']:.4f}",
            flush=True,
        )
        if metrics["MRR@5"] > best_mrr5:
            best_mrr5 = metrics["MRR@5"]
            best_metrics = metrics
            best_dev_top = (top_idx.copy(), top_scores.copy(), rankings)
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            # Also encode test immediately while best weights are loaded!
            test_emb = encode_all(model, tokenizer, test_q, args.pool_type, batch_size=48, max_length=256, dtype=dtype)
            sim_t = test_emb @ doc_emb.T
            _, t_idx, t_sc = scores_to_rankings(sim_t, uids, top_k=200)
            save_topk_cache(args.exp_id, "test", test_df["post_id"].tolist(), t_idx, t_sc)
            print(f"  -> New BEST saved + test cached (MRR@5={best_mrr5:.4f})", flush=True)

    assert best_dev_top is not None and best_metrics is not None
    save_topk_cache(args.exp_id, "dev", dev_df["post_id"].tolist(), best_dev_top[0], best_dev_top[1])
    save_predictions(dev_df["post_id"].tolist(), best_dev_top[2], PRED_DIR / f"dev_{args.exp_id}.tsv")
    log_experiment(
        exp_id=args.exp_id,
        stage="dense_ft",
        description=f"Fine-tuned {args.model} (lora={args.use_lora}, miners={args.miners})",
        metrics=best_metrics,
        config=vars(args),
        split="dev",
    )
    print(f"DONE {args.exp_id}! Best DEV MRR@5={best_mrr5:.4f}", flush=True)


if __name__ == "__main__":
    main()

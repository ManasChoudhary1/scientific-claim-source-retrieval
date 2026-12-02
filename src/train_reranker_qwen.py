"""LoRA Listwise InfoNCE Fine-Tuning for Qwen3-Reranker (optimizes exact logit('yes') - logit('no')).

Strict anti-leakage protocol:
- Hard negatives are drawn strictly from the 6,946 train-only papers (never the 772 dev papers).
- Validates on eval_pool top-val_top_k after every epoch, saves best merged checkpoint by dev MRR@5,
  then scores full eval_top_k on dev & test.
"""
from __future__ import annotations

import argparse
import gc
import math
import random
import time
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from src.train_reranker import ListwiseTrainDataset, build_train_neg_pools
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
)

MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_qwen_prompt_helpers(tokenizer):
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

    def format_pair(qt: str, dt: str) -> str:
        return f"<Instruct>: {instruction}\n<Query>: {qt}\n<Document>: {dt}"

    def tokenize_prompts(prompts: List[str], max_len: int):
        max_body = max_len - len(prefix_tokens) - len(suffix_tokens)
        enc = tokenizer(
            prompts,
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=max_body,
        )
        ids_list = [prefix_tokens + ids + suffix_tokens for ids in enc["input_ids"]]
        return tokenizer.pad({"input_ids": ids_list}, padding=True, return_tensors="pt")

    return token_true_id, token_false_id, format_pair, tokenize_prompts


@torch.no_grad()
def evaluate_qwen_on_pool(
    model,
    tokenizer,
    queries: List[str],
    doc_texts: List[str],
    cand_idx: np.ndarray,
    batch_size: int = 24,
    max_length: int = 512,
    dtype=torch.bfloat16,
) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    token_true_id, token_false_id, format_pair, tokenize_prompts = build_qwen_prompt_helpers(tokenizer)

    n_q, k = cand_idx.shape
    prompts = [format_pair(queries[qi], doc_texts[int(di)]) for qi in range(n_q) for di in cand_idx[qi]]
    n_pairs = len(prompts)
    order = np.argsort([len(p) for p in prompts])
    inv_order = np.argsort(order)
    scores = np.empty(n_pairs, dtype=np.float32)

    for start in range(0, n_pairs, batch_size):
        idxs = order[start : start + batch_size]
        enc = tokenize_prompts([prompts[i] for i in idxs], max_len=max_length).to(device)
        with torch.amp.autocast("cuda", dtype=dtype):
            try:
                lg = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            except TypeError:
                lg = model(**enc, use_cache=False).logits[:, -1, :]
        sc = (lg[:, token_true_id].float() - lg[:, token_false_id].float()).cpu().numpy()
        scores[start : start + len(idxs)] = sc
    return scores[inv_order].reshape(n_q, k)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_id", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-Reranker-0.6B")
    parser.add_argument("--miners", nargs="+", default=["dense_qwen3_06b_zs", "lex_hybrid"])
    parser.add_argument("--eval_pool", required=True)
    parser.add_argument("--eval_top_k", type=int, default=60)
    parser.add_argument("--val_top_k", type=int, default=35)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=320)
    parser.add_argument("--eval_max_length", type=int, default=512)
    parser.add_argument("--doc_mode", default="rich")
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

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    model.to(device)

    token_true_id, token_false_id, format_pair, tokenize_prompts = build_qwen_prompt_helpers(tokenizer)

    ds = ListwiseTrainDataset(
        train_queries, gold_indices, neg_pools, doc_texts,
        group_size=args.group_size, seed=args.seed,
    )

    def collate_fn(batch):
        prompts = [format_pair(q, d) for q, docs in batch for d in docs]
        return tokenize_prompts(prompts, max_len=args.max_length), len(batch)

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
    total_steps = math.ceil(len(loader) / args.grad_accum) * args.epochs
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    save_dir = MODELS_DIR / args.exp_id
    adapter_dir = save_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    best_mrr5 = -1.0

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
                try:
                    lg = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                except TypeError:
                    lg = model(**enc, use_cache=False).logits[:, -1, :]
                scores = (lg[:, token_true_id].float() - lg[:, token_false_id].float()).view(bsz, args.group_size)
                loss = F.cross_entropy(scores, targets) / args.grad_accum

            loss.backward()
            running_loss += loss.item() * args.grad_accum

            if step % args.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step % 400 == 0:
                print(
                    f"  Epoch {epoch} step {step}/{len(loader)} | loss={running_loss/step:.4f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        dev_scores = evaluate_qwen_on_pool(
            model, tokenizer, dev_queries, doc_texts, dev_val_idx,
            batch_size=24, max_length=args.eval_max_length, dtype=dtype,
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
            model.save_pretrained(adapter_dir)
            tokenizer.save_pretrained(adapter_dir)
            print(f"  -> New BEST adapter saved (MRR@5={best_mrr5:.4f})", flush=True)

    # Merge best adapter & score full eval_top_k on dev and test
    print(f"Merging best adapter ({adapter_dir}) and scoring dev & test top-{args.eval_top_k}...", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    base_m = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    best_model = PeftModel.from_pretrained(base_m, adapter_dir).merge_and_unload()
    best_model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    best_model = best_model.to(device)

    best_dev_scores = evaluate_qwen_on_pool(
        best_model, tokenizer, dev_queries, doc_texts, dev_cand_idx,
        batch_size=24, max_length=args.eval_max_length, dtype=dtype,
    )
    ord_d = np.argsort(-best_dev_scores, axis=1)
    sorted_dev_idx = np.take_along_axis(dev_cand_idx, ord_d, axis=1)
    sorted_dev_scores = np.take_along_axis(best_dev_scores, ord_d, axis=1)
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
        description=f"LoRA Listwise FT {args.model} (r={args.lora_r}, G={args.group_size}) on {args.eval_pool}@{args.eval_top_k}",
        metrics=best_metrics,
        config=vars(args),
        split="dev",
    )

    test_pids, test_pool_idx, _ = load_topk_cache(args.eval_pool, "test")
    test_cand_idx = test_pool_idx[:, : args.eval_top_k]
    test_scores = evaluate_qwen_on_pool(
        best_model, tokenizer, test_queries, doc_texts, test_cand_idx,
        batch_size=24, max_length=args.eval_max_length, dtype=dtype,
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

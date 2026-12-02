"""Second-stage neural rerankers: Cross-Encoders (BGE-reranker, DeBERTa) & Open-LLM Rerankers (Qwen3-Reranker)."""
from __future__ import annotations

import argparse
import gc
import time
from typing import List, Optional

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

from src.utils import (
    PRED_DIR,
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


def score_cross_encoder(
    model_name_or_path: str,
    queries: List[str],
    doc_texts: List[str],
    cand_idx: np.ndarray,
    batch_size: int = 64,
    max_length: int = 512,
    use_bf16: bool = True,
) -> np.ndarray:
    """Score (N_q, K) candidate pairs with a sequence-classification cross-encoder."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and use_bf16 and torch.cuda.is_bf16_supported()) else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        torch_dtype=dtype if device == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    n_q, k = cand_idx.shape
    # Flatten pairs & sort by total char length for fast minimal-padding batching
    flat_q = []
    flat_d = []
    for qi in range(n_q):
        qt = queries[qi]
        for di in cand_idx[qi]:
            flat_q.append(qt)
            flat_d.append(doc_texts[int(di)])

    n_pairs = len(flat_q)
    order = np.argsort([len(flat_q[i]) + len(flat_d[i]) for i in range(n_pairs)])
    inv_order = np.argsort(order)

    scores = np.empty(n_pairs, dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, n_pairs, batch_size):
            idxs = order[start : start + batch_size]
            bq = [flat_q[i] for i in idxs]
            bd = [flat_d[i] for i in idxs]
            enc = tokenizer(
                bq,
                bd,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                logits = model(**enc).logits
            if logits.ndim == 2 and logits.shape[1] == 1:
                s = logits.squeeze(-1)
            elif logits.ndim == 2 and logits.shape[1] >= 2:
                s = logits[:, -1]
            else:
                s = logits
            scores[start : start + len(idxs)] = s.float().cpu().numpy()
            if (start // batch_size) % 200 == 0:
                print(f"  Scored {min(start + batch_size, n_pairs)}/{n_pairs} ({time.time()-t0:.1f}s)", flush=True)

    scores = scores[inv_order].reshape(n_q, k)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return scores


def score_qwen3_reranker(
    model_name_or_path: str,
    queries: List[str],
    doc_texts: List[str],
    cand_idx: np.ndarray,
    batch_size: int = 16,
    max_length: int = 512,
    use_bf16: bool = True,
    load_in_4bit: bool = False,
) -> np.ndarray:
    """Score (N_q, K) candidate pairs using Qwen3-Reranker exact P(yes)/(P(yes)+P(no)) log-odds."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and use_bf16 and torch.cuda.is_bf16_supported()) else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, padding_side="left")
    if load_in_4bit and device == "cuda":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype if device == "cuda" else torch.float32,
        ).to(device)
    model.eval()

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
    with torch.no_grad():
        for start in range(0, n_pairs, batch_size):
            idxs = order[start : start + batch_size]
            batch_prompts = [prompts[i] for i in idxs]
            enc = tokenizer(
                batch_prompts,
                padding=False,
                truncation="longest_first",
                return_attention_mask=False,
                max_length=max_body,
            )
            input_ids_list = [prefix_tokens + ids + suffix_tokens for ids in enc["input_ids"]]
            padded = tokenizer.pad(
                {"input_ids": input_ids_list},
                padding=True,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                try:
                    logits = model(**padded, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                except TypeError:
                    logits = model(**padded, use_cache=False).logits[:, -1, :]
            true_l = logits[:, token_true_id].float()
            false_l = logits[:, token_false_id].float()
            # Log-odds (logit difference) preserves clean ranking resolution even near 0.9999!
            log_odds = (true_l - false_l).cpu().numpy()
            scores[start : start + len(idxs)] = log_odds
            if (start // batch_size) % 200 == 0:
                print(f"  [Qwen3-Reranker] {min(start + batch_size, n_pairs)}/{n_pairs} ({time.time()-t0:.1f}s)", flush=True)

    scores = scores[inv_order].reshape(n_q, k)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_id", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--arch", default="cross_encoder", choices=["cross_encoder", "qwen3_reranker"])
    parser.add_argument("--pool", required=True, help="Cached pool name, e.g. pool_v1")
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--splits", nargs="+", default=["dev", "test"])
    parser.add_argument("--doc_mode", default="rich")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--stage", default="rerank_zs")
    args = parser.parse_args()

    col = load_collection()
    uids = col["cord_uid"].tolist()
    uid_arr = np.asarray(uids)
    doc_texts = build_doc_texts(col, mode=args.doc_mode)

    for split in args.splits:
        qdf = load_queries(split)
        queries = [clean_tweet(q) for q in qdf["tweet_text"].tolist()]
        pids, pool_idx, _ = load_topk_cache(args.pool, split)
        cand_idx = pool_idx[:, : args.top_k]

        print(f"\n=== Reranker {args.exp_id} ({args.model}) on {split} (N={len(queries)}, K={cand_idx.shape[1]}) ===")
        if args.arch == "cross_encoder":
            cand_scores = score_cross_encoder(
                args.model, queries, doc_texts, cand_idx,
                batch_size=args.batch_size, max_length=args.max_length,
            )
        else:
            cand_scores = score_qwen3_reranker(
                args.model, queries, doc_texts, cand_idx,
                batch_size=args.batch_size, max_length=args.max_length,
                load_in_4bit=args.load_in_4bit,
            )

        # Sort candidates by reranker score descending
        order = np.argsort(-cand_scores, axis=1)
        sorted_idx = np.take_along_axis(cand_idx, order, axis=1)
        sorted_scores = np.take_along_axis(cand_scores, order, axis=1)

        save_topk_cache(args.exp_id, split, pids, sorted_idx, sorted_scores)
        rankings = [uid_arr[row].tolist() for row in sorted_idx]

        if split == "dev":
            metrics = evaluate_rankings(qdf["cord_uid"].tolist(), rankings)
            print(
                f"  [{args.exp_id}] DEV | MRR@1={metrics['MRR@1']:.4f} MRR@5={metrics['MRR@5']:.4f} "
                f"R@5={metrics['R@5']:.4f} R@20={metrics['R@20']:.4f} R@50={metrics['R@50']:.4f}"
            )
            log_experiment(
                exp_id=args.exp_id,
                stage=args.stage,
                description=f"Reranker {args.model} over {args.pool} top-{args.top_k}",
                metrics=metrics,
                config={"model": args.model, "arch": args.arch, "pool": args.pool, "top_k": args.top_k},
                split="dev",
            )
            save_predictions(pids.tolist(), rankings, PRED_DIR / f"dev_{args.exp_id}.tsv")
        else:
            print(f"  [{args.exp_id}] {split} cached top-{cand_idx.shape[1]}.")


if __name__ == "__main__":
    main()

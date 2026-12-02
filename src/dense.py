"""Dense bi-encoder retrieval (zero-shot & fine-tuned checkpoints) on local GPU."""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import BitsAndBytesConfig

from src.utils import (
    build_doc_texts,
    clean_tweet,
    evaluate_rankings,
    load_collection,
    load_queries,
    log_experiment,
    save_predictions,
    save_topk_cache,
    scores_to_rankings,
    PRED_DIR,
)

MODEL_PRESETS: Dict[str, Dict] = {
    "bge_m3_zs": {
        "model_name": "BAAI/bge-m3",
        "query_prefix": "",
        "doc_prefix": "",
        "doc_mode": "rich",
        "max_seq_length": 512,
        "batch_size": 32,
    },
    "e5_large_zs": {
        "model_name": "intfloat/e5-large-v2",
        "query_prefix": "query: ",
        "doc_prefix": "passage: ",
        "doc_mode": "rich",
        "max_seq_length": 512,
        "batch_size": 48,
    },
    "bge_large_zs": {
        "model_name": "BAAI/bge-large-en-v1.5",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "doc_prefix": "",
        "doc_mode": "rich",
        "max_seq_length": 512,
        "batch_size": 48,
    },
    "qwen3_06b_zs": {
        "model_name": "Qwen/Qwen3-Embedding-0.6B",
        "query_prefix": "Instruct: Given a social media post implicitly referencing a scientific study, retrieve the matching scientific paper.\nQuery: ",
        "doc_prefix": "",
        "doc_mode": "rich",
        "max_seq_length": 512,
        "batch_size": 16,
    },
    "arctic_l2_zs": {
        "model_name": "Snowflake/snowflake-arctic-embed-l-v2.0",
        "query_prefix": "query: ",
        "doc_prefix": "",
        "doc_mode": "rich",
        "max_seq_length": 512,
        "batch_size": 32,
    },
    "qwen3_4b_zs_4bit": {
        "model_name": "Qwen/Qwen3-Embedding-4B",
        "query_prefix": "Instruct: Given a social media post implicitly referencing a scientific study, retrieve the matching scientific paper.\nQuery: ",
        "doc_prefix": "",
        "doc_mode": "rich",
        "max_seq_length": 512,
        "batch_size": 8,
        "load_in_4bit": True,
    },
}


def encode_and_retrieve(
    exp_id: str,
    model_name_or_path: str,
    splits: List[str],
    query_prefix: str = "",
    doc_prefix: str = "",
    doc_mode: str = "rich",
    max_seq_length: int = 512,
    batch_size: int = 32,
    top_k: int = 200,
    stage: str = "dense_zs",
    description: Optional[str] = None,
    use_bf16: bool = True,
    load_in_4bit: bool = False,
) -> Dict[str, float]:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (use_bf16 and torch.cuda.is_bf16_supported()) else torch.float16
    model_kwargs = {}
    if device == "cuda":
        if load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["torch_dtype"] = dtype

    print(f"\n=== Dense Model: {exp_id} ({model_name_or_path}) on {device} (4bit={load_in_4bit}) ===")
    model = SentenceTransformer(
        model_name_or_path,
        device=None if load_in_4bit else device,
        trust_remote_code=True,
        model_kwargs=model_kwargs,
    )
    model.max_seq_length = max_seq_length

    col = load_collection()
    uids = col["cord_uid"].tolist()
    doc_texts = [doc_prefix + t for t in build_doc_texts(col, mode=doc_mode)]

    print(f"Encoding {len(doc_texts)} documents (mode={doc_mode}, max_len={max_seq_length})...")
    doc_emb = model.encode(
        doc_texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    dev_metrics: Dict[str, float] = {}
    for split in splits:
        qdf = load_queries(split)
        q_texts = [query_prefix + clean_tweet(q) for q in qdf["tweet_text"].tolist()]
        print(f"Encoding {len(q_texts)} {split} queries...")
        q_emb = model.encode(
            q_texts,
            batch_size=batch_size * 2,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        # Compute exact cosine similarity matrix on GPU in chunks to stay fast & low-VRAM
        sim = (q_emb @ doc_emb.T).astype(np.float32)
        rankings, top_idx, top_scores = scores_to_rankings(sim, uids, top_k=top_k)
        save_topk_cache(exp_id, split, qdf["post_id"].tolist(), top_idx, top_scores)

        if split == "dev":
            dev_metrics = evaluate_rankings(qdf["cord_uid"].tolist(), rankings)
            elapsed = time.time() - t0
            print(
                f"  [{exp_id}] DEV ({elapsed:.1f}s) | MRR@1={dev_metrics['MRR@1']:.4f} "
                f"MRR@5={dev_metrics['MRR@5']:.4f} R@5={dev_metrics['R@5']:.4f} "
                f"R@20={dev_metrics['R@20']:.4f} R@50={dev_metrics['R@50']:.4f} R@100={dev_metrics['R@100']:.4f}"
            )
            log_experiment(
                exp_id=exp_id,
                stage=stage,
                description=description or f"Dense retriever {model_name_or_path} (doc_mode={doc_mode})",
                metrics=dev_metrics,
                config={
                    "model": model_name_or_path,
                    "doc_mode": doc_mode,
                    "max_seq_length": max_seq_length,
                    "query_prefix": query_prefix,
                },
                split="dev",
            )
            save_predictions(qdf["post_id"].tolist(), rankings, PRED_DIR / f"dev_{exp_id}.tsv")
        elif split == "train":
            m = evaluate_rankings(qdf["cord_uid"].tolist(), rankings)
            print(f"  [{exp_id}] TRAIN | MRR@5={m['MRR@5']:.4f} R@50={m['R@50']:.4f} R@100={m['R@100']:.4f}")
        else:
            print(f"  [{exp_id}] TEST cached top-{top_k} successfully.")

    del model, doc_emb
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dev_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--presets", nargs="+", default=["qwen3_06b_zs", "bge_m3_zs", "e5_large_zs"])
    parser.add_argument("--splits", nargs="+", default=["dev", "test"], choices=["train", "dev", "test"])
    parser.add_argument("--doc_mode", type=str, default=None)
    parser.add_argument("--top_k", type=int, default=200)
    # Custom checkpoint mode
    parser.add_argument("--custom_id", type=str, default=None)
    parser.add_argument("--custom_model", type=str, default=None)
    parser.add_argument("--query_prefix", type=str, default="")
    parser.add_argument("--doc_prefix", type=str, default="")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--stage", type=str, default="dense_ft")
    parser.add_argument("--load_in_4bit", action="store_true")
    args = parser.parse_args()

    if args.custom_id and args.custom_model:
        encode_and_retrieve(
            exp_id=args.custom_id,
            model_name_or_path=args.custom_model,
            splits=args.splits,
            query_prefix=args.query_prefix,
            doc_prefix=args.doc_prefix,
            doc_mode=args.doc_mode or "rich",
            batch_size=args.batch_size,
            top_k=args.top_k,
            stage=args.stage,
            load_in_4bit=args.load_in_4bit,
        )
        return

    for preset_name in args.presets:
        cfg = dict(MODEL_PRESETS[preset_name])
        if args.doc_mode:
            cfg["doc_mode"] = args.doc_mode
            exp_id = f"dense_{preset_name}_{args.doc_mode}"
        else:
            exp_id = f"dense_{preset_name}"
        encode_and_retrieve(
            exp_id=exp_id,
            model_name_or_path=cfg["model_name"],
            splits=args.splits,
            query_prefix=cfg["query_prefix"],
            doc_prefix=cfg["doc_prefix"],
            doc_mode=cfg["doc_mode"],
            max_seq_length=cfg["max_seq_length"],
            batch_size=cfg["batch_size"],
            top_k=args.top_k,
            stage="dense_zs",
            load_in_4bit=cfg.get("load_in_4bit", args.load_in_4bit),
        )


if __name__ == "__main__":
    main()

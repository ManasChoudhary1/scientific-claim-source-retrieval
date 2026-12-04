"""End-to-end reproducible CLI pipeline for CheckThat! 2025 Task 4b (Scientific Claim Source Retrieval).

Usage:
    python -m src.pipeline --mode reproduce_from_cache   # Re-runs stacking & evaluation from cached predictions
    python -m src.pipeline --mode full_local             # Runs lexical, local dense, fusion, reranking, stacking, eval
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from src.utils import EXP_DIR, PRED_DIR, ROOT_DIR


def run_step(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    rc = subprocess.call(cmd, cwd=str(ROOT_DIR))
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="CheckThat! 2025 Subtask 4b Retrieval & Reranking Pipeline")
    parser.add_argument(
        "--mode",
        default="reproduce_from_cache",
        choices=["reproduce_from_cache", "full_local"],
        help="reproduce_from_cache runs stacking + evaluation on cached retrieval/reranker scores; "
             "full_local runs lexical + local dense + Stage-1 fusion + local fine-tuned rerankers + stacking + eval.",
    )
    parser.add_argument("--eval_test", action="store_true", help="Run evaluate_4b.py against test_gold (final scoring only).")
    args = parser.parse_args()
    py = sys.executable

    if args.mode == "full_local":
        # Stage 1: Lexical Retrieval Suite
        run_step([py, "-m", "src.lexical", "--splits", "train", "dev", "test", "--top_k", "200"])

        # Stage 2: Local Zero-Shot Dense Bi-Encoders
        run_step([py, "-m", "src.dense", "--presets", "qwen3_06b_zs", "--splits", "train", "dev", "test", "--top_k", "200"])
        run_step([py, "-m", "src.dense", "--presets", "bge_m3_zs", "bge_large_zs", "--splits", "dev", "test", "--top_k", "200"])

        # Stage 3: Fine-Tuned Bi-Encoder (BF16 + LoRA with strict train-only hard negatives)
        run_step([
            py, "-m", "src.train_biencoder",
            "--exp_id", "dense_bge_large_ft",
            "--model", "BAAI/bge-large-en-v1.5",
            "--pool_type", "cls",
            "--query_prefix", "Represent this sentence for searching relevant passages: ",
            "--use_lora", "--lora_r", "32",
            "--miners", "dense_qwen3_06b_zs", "lex_hybrid",
            "--n_hard", "1", "--batch_size", "12", "--grad_accum", "4",
            "--epochs", "1", "--lr", "2e-4", "--max_doc_len", "320", "--max_q_len", "96",
        ])

        # Stage 4: Stage-1 Hybrid Fusion Pools
        local_models = ["lex_bm25f_meta", "lex_tfidf_wc", "dense_qwen3_06b_zs", "dense_bge_m3_zs"]
        run_step([
            py, "-m", "src.fusion",
            "--exp_id", "pool_local_v0",
            "--models", *local_models,
            "--norm", "minmax", "--optimize", "--splits", "dev", "test", "--top_k", "100", "--stage", "fusion_stage1",
        ])

        stage1_models = [*local_models, "dense_bge_large_ft"]
        if (EXP_DIR / "cache" / "dense_qwen3_4b_zs__dev.npz").exists():
            stage1_models.append("dense_qwen3_4b_zs")
        run_step([
            py, "-m", "src.fusion",
            "--exp_id", "pool_stage1",
            "--models", *stage1_models,
            "--norm", "minmax", "--optimize", "--splits", "dev", "test", "--top_k", "100", "--stage", "fusion_stage1",
        ])

        stage1_v2_models = list(stage1_models)
        if (EXP_DIR / "cache" / "dense_qwen3_8b_zs__dev.npz").exists():
            stage1_v2_models.append("dense_qwen3_8b_zs")
        run_step([
            py, "-m", "src.fusion",
            "--exp_id", "pool_stage1_v2",
            "--models", *stage1_v2_models,
            "--norm", "minmax", "--optimize", "--splits", "dev", "test", "--top_k", "100", "--stage", "fusion_stage1",
        ])

        # Stage 5: Second-Stage Neural Rerankers (Zero-Shot + BF16 LoRA Listwise InfoNCE FT)
        run_step([
            py, "-m", "src.rerank",
            "--exp_id", "rerank_bge_m3_zs_v0",
            "--model", "BAAI/bge-reranker-v2-m3",
            "--arch", "cross_encoder",
            "--pool", "pool_local_v0", "--top_k", "50", "--splits", "dev", "test", "--batch_size", "32",
        ])
        miners = ["dense_qwen3_06b_zs", "lex_hybrid"]
        if (EXP_DIR / "cache" / "dense_qwen3_4b_zs__train.npz").exists():
            miners.insert(0, "dense_qwen3_4b_zs")

        run_step([
            py, "-m", "src.train_reranker",
            "--exp_id", "rerank_bge_m3_ft",
            "--model", "BAAI/bge-reranker-v2-m3",
            "--use_lora", "--lora_r", "32",
            "--miners", *miners,
            "--eval_pool", "pool_stage1", "--eval_top_k", "60", "--val_top_k", "35",
            "--group_size", "6", "--batch_size", "2", "--grad_accum", "8",
            "--epochs", "1", "--lr", "1.5e-4", "--max_length", "320", "--eval_max_length", "512", "--eval_batch_size", "16",
        ])
        run_step([
            py, "-m", "src.train_reranker",
            "--exp_id", "rerank_deberta_large_ft",
            "--model", "microsoft/deberta-v3-large",
            "--use_lora", "--lora_r", "32",
            "--miners", *miners,
            "--eval_pool", "pool_stage1_v2", "--eval_top_k", "50",
            "--group_size", "4", "--batch_size", "2", "--grad_accum", "8",
            "--epochs", "1", "--lr", "1.5e-4", "--max_length", "256", "--eval_max_length", "448", "--eval_batch_size", "16",
        ])

    # Stage 6: Meta-Ranking / Stacking over all available cached base models
    candidate_models = [
        "lex_bm25f_meta",
        "lex_tfidf_wc",
        "dense_qwen3_8b_zs",
        "dense_qwen3_4b_zs",
        "dense_qwen3_06b_zs",
        "dense_bge_m3_zs",
        "dense_bge_large_ft",
        "rerank_bge_m3_zs_v0",
        "rerank_bge_m3_ft",
        "rerank_deberta_large_ft",
    ]
    avail_models = [
        m for m in candidate_models
        if (EXP_DIR / "cache" / f"{m}__dev.npz").exists() and (EXP_DIR / "cache" / f"{m}__test.npz").exists()
    ]
    pool_name = "pool_stage1_v2" if (EXP_DIR / "cache" / "pool_stage1_v2__dev.npz").exists() else "pool_stage1"
    print(f"Stacking {len(avail_models)} available models over {pool_name}: {avail_models}")

    run_step([
        py, "-m", "src.stacking",
        "--exp_id", "final_stack",
        "--pool", pool_name,
        "--pool_k", "60",
        "--models", *avail_models,
    ])

    # Official Scorer Verification on Dev
    run_step([
        py, "evaluate_4b.py",
        "--gold", "data/subtask4b_query_tweets_dev.tsv",
        "--pred", str(PRED_DIR / "dev_final_stack.tsv"),
    ])

    if args.eval_test:
        run_step([
            py, "evaluate_4b.py",
            "--gold", "data/subtask4b_query_tweets_test_gold.tsv",
            "--pred", str(PRED_DIR / "test_predictions.tsv"),
        ])


if __name__ == "__main__":
    main()

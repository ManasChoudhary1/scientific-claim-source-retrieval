"""Kaggle T4x2 Kernel 4: Parallel Listwise Fine-Tuning of Two Top Cross-Encoder Families.

GPU 0: BAAI/bge-reranker-v2-m3 (568M XLM-RoBERTa-Large)
GPU 1: microsoft/deberta-v3-large (435M DeBERTa-v3-Large)

Uses isolated subprocess.Popen with CUDA_VISIBLE_DEVICES=0 and CUDA_VISIBLE_DEVICES=1
so parent allocates 0 CUDA memory and each worker gets a full T4 (14.56 GiB).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


def ensure_pkgs():
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "transformers>=4.51.0", "accelerate", "sentencepiece", "protobuf",
    ])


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


def build_rich_docs(col):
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
    import numpy as np
    uid_arr = np.asarray(uids)
    mrr1 = mrr5 = mrr10 = r5 = r20 = r50 = 0.0
    n = len(gold_uids)
    for g, row in zip(gold_uids, top_idx):
        ranked = uid_arr[row].tolist()
        if g in ranked:
            rk = ranked.index(g) + 1
            if rk == 1: mrr1 += 1.0
            if rk <= 5: mrr5 += 1.0 / rk; r5 += 1.0
            if rk <= 10: mrr10 += 1.0 / rk
            if rk <= 20: r20 += 1.0
            if rk <= 50: r50 += 1.0
    return {
        "MRR@1": round(mrr1 / n, 6),
        "MRR@5": round(mrr5 / n, 6),
        "MRR@10": round(mrr10 / n, 6),
        "R@5": round(r5 / n, 6),
        "R@20": round(r20 / n, 6),
        "R@50": round(r50 / n, 6),
    }


def run_worker(cfg_json: str):
    import math
    import random
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    cfg = json.loads(cfg_json)
    exp_id = cfg["exp_id"]
    model_name = cfg["model_name"]
    lr = cfg["lr"]
    epochs = cfg["epochs"]
    group_size = cfg["group_size"]
    top_k = cfg["top_k"]

    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    device = torch.device("cuda")
    print(f"[{exp_id}] Visible GPUs={torch.cuda.device_count()} ({torch.cuda.get_device_name(0)})", flush=True)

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

    # Build train-only hard negative pools
    uid2idx = {u: i for i, u in enumerate(uids)}
    gold_indices = [uid2idx[u] for u in train_df["cord_uid"].astype(str).tolist()]
    train_doc_set = set(gold_indices)
    miner_files = ["dense_qwen3_4b_zs__train.npz", "dense_qwen3_06b_zs__train.npz", "lex_hybrid__train.npz"]
    caches = [np.load(POOLS_DIR / f)["top_idx"] for f in miner_files if (POOLS_DIR / f).exists()]
    assert caches, f"No train miner files found in {POOLS_DIR}"

    neg_pools = []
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
                        if len(negs) >= 50:
                            break
            if len(negs) >= 50:
                break
        neg_pools.append(negs)

    dev_pool = np.load(POOLS_DIR / "pool_stage1__dev.npz", allow_pickle=True)
    test_pool = np.load(POOLS_DIR / "pool_stage1__test.npz", allow_pickle=True)
    dev_cand = dev_pool["top_idx"][:, :top_k]
    test_cand = test_pool["top_idx"][:, :top_k]

    class ListwiseDataset(Dataset):
        def __init__(self):
            self.rng = random.Random(42)
            self.all_train_docs = list(train_doc_set)

        def __len__(self):
            return len(train_q)

        def __getitem__(self, idx):
            q = train_q[idx]
            pos = gold_indices[idx]
            pool = neg_pools[idx]
            n_neg = group_size - 1
            top_half = pool[: min(10, len(pool))]
            mid_half = pool[min(10, len(pool)) : min(40, len(pool))]
            negs = []
            k_top = min(len(top_half), max(3, n_neg // 2))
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
            return q, [doc_texts[pos]] + [doc_texts[d] for d in negs[:n_neg]]

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=1, ignore_mismatched_sizes=True, trust_remote_code=True
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.to(device)

    @torch.no_grad()
    def score_pool_fn(mdl, queries, cand_idx):
        mdl.eval()
        n_q, k = cand_idx.shape
        fq, fd = [], []
        for qi in range(n_q):
            qt = queries[qi]
            for di in cand_idx[qi]:
                fq.append(qt)
                fd.append(doc_texts[int(di)])
        n_pairs = len(fq)
        order = np.argsort([len(fq[i]) + len(fd[i]) for i in range(n_pairs)])
        inv_order = np.argsort(order)
        scores = np.empty(n_pairs, dtype=np.float32)
        bs = 48
        for start in range(0, n_pairs, bs):
            idxs = order[start : start + bs]
            enc = tokenizer(
                [fq[i] for i in idxs], [fd[i] for i in idxs],
                padding=True, truncation=True, max_length=512, return_tensors="pt",
            ).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = mdl(**enc).logits.squeeze(-1)
            scores[start : start + len(idxs)] = logits.float().cpu().numpy()
        return scores[inv_order].reshape(n_q, k)

    ds = ListwiseDataset()

    def collate_fn(batch):
        fq, fd = [], []
        for q, docs in batch:
            for d in docs:
                fq.append(q)
                fd.append(d)
        return tokenizer(fq, fd, padding=True, truncation=True, max_length=320, return_tensors="pt"), len(batch)

    batch_size = 2
    grad_accum = 8
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=2)
    total_steps = math.ceil(len(loader) / grad_accum) * epochs

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda")

    save_dir = OUT_DIR / f"ckpt_{exp_id}"
    best_mrr5 = -1.0
    best_dev_scores = None
    best_metrics = None

    print(f"[{exp_id}] Training {model_name} | epochs={epochs} G={group_size} steps={total_steps}", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        optimizer.zero_grad()

        for step, (enc, bsz) in enumerate(loader, start=1):
            enc = {k: v.to(device) for k, v in enc.items()}
            targets = torch.zeros(bsz, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(**enc).logits.squeeze(-1).view(bsz, group_size)
                loss = F.cross_entropy(logits, targets) / grad_accum
            scaler.scale(loss).backward()
            running_loss += loss.item() * grad_accum

            if step % grad_accum == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            if step % 600 == 0:
                print(f"[{exp_id}] Ep {epoch} step {step}/{len(loader)} loss={running_loss/step:.4f} ({time.time()-t0:.0f}s)", flush=True)

        dev_scores = score_pool_fn(model, dev_q, dev_cand)
        ord_ = np.argsort(-dev_scores, axis=1)
        sorted_idx = np.take_along_axis(dev_cand, ord_, axis=1)
        m = eval_mrr(dev_df["cord_uid"].astype(str).tolist(), sorted_idx, uids)
        print(f"[{exp_id}] Ep {epoch} DEV ({time.time()-t0:.0f}s): {m}", flush=True)

        if m["MRR@5"] > best_mrr5:
            best_mrr5 = m["MRR@5"]
            best_dev_scores = dev_scores.copy()
            best_metrics = m
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)

    ord_d = np.argsort(-best_dev_scores, axis=1)
    np.savez_compressed(
        OUT_DIR / f"{exp_id}__dev.npz",
        post_ids=dev_pool["post_ids"],
        top_idx=np.take_along_axis(dev_cand, ord_d, axis=1).astype(np.int32),
        top_scores=np.take_along_axis(best_dev_scores, ord_d, axis=1).astype(np.float32),
    )

    best_model = AutoModelForSequenceClassification.from_pretrained(save_dir, trust_remote_code=True).to(device)
    test_scores = score_pool_fn(best_model, test_q, test_cand)
    ord_t = np.argsort(-test_scores, axis=1)
    np.savez_compressed(
        OUT_DIR / f"{exp_id}__test.npz",
        post_ids=test_pool["post_ids"],
        top_idx=np.take_along_axis(test_cand, ord_t, axis=1).astype(np.int32),
        top_scores=np.take_along_axis(test_scores, ord_t, axis=1).astype(np.float32),
    )

    shutil.rmtree(save_dir, ignore_errors=True)
    (OUT_DIR / f"metrics_{exp_id}.json").write_text(json.dumps(best_metrics, indent=2))
    print(f"[{exp_id}] DONE! Best MRR@5={best_mrr5:.4f}", flush=True)


def main():
    ensure_pkgs()
    import torch
    configs = [
        {
            "exp_id": "rerank_bge_m3_ft",
            "model_name": "BAAI/bge-reranker-v2-m3",
            "lr": 1.5e-5,
            "epochs": 3,
            "group_size": 8,
            "top_k": 50,
        },
        {
            "exp_id": "rerank_deberta_large_ft",
            "model_name": "microsoft/deberta-v3-large",
            "lr": 1.2e-5,
            "epochs": 3,
            "group_size": 8,
            "top_k": 50,
        },
    ]
    n_gpus = torch.cuda.device_count()
    print(f"Parent detected {n_gpus} GPU(s).", flush=True)
    if n_gpus >= 2:
        procs = []
        for g, cfg in enumerate(configs):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(g)
            env["TOKENIZERS_PARALLELISM"] = "false"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            p = subprocess.Popen([sys.executable, __file__, "--worker", json.dumps(cfg)], env=env)
            procs.append(p)
        for p in procs:
            rc = p.wait()
            assert rc == 0, f"Worker exited with code {rc}"
    else:
        for cfg in configs:
            run_worker(json.dumps(cfg))


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2])
    else:
        main()

import argparse
import ast
import pandas as pd


def mrr_at_k(gold, pred, k):
    total = 0.0
    for pid, uid in gold.items():
        ranked = pred.get(pid, [])[:k]
        total += 1.0 / (ranked.index(uid) + 1) if uid in ranked else 0.0
    return total / len(gold)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    a = ap.parse_args()
    g = pd.read_csv(a.gold, sep="\t", dtype=str)
    p = pd.read_csv(a.pred, sep="\t", dtype=str)
    gold = dict(zip(g.post_id, g.cord_uid))
    pred = {pid: ast.literal_eval(x) for pid, x in zip(p.post_id, p.preds)}
    missing = set(gold) - set(pred)
    if missing:
        print(f"WARNING: {len(missing)} tweets have no prediction (scored 0)")
    for k in (1, 5, 10):
        print(f"MRR@{k}: {mrr_at_k(gold, pred, k):.4f}")

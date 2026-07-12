#!/usr/bin/env python
"""
analyze_results.py — aggregate results/results_<dataset>.jsonl into the paper's
mean +/- std table, and check the decoupling identity (detach=True == routing-OFF).

Usage:
  python analyze_results.py --dataset ml-1m
"""

import argparse
import collections
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()

    path = f"results/results_{args.dataset}.jsonl"
    rows = [json.loads(l) for l in open(path)]

    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    per_seed = collections.defaultdict(dict)
    for r in rows:
        agg[r["model"]]["r"].append(r["recall@20"])
        agg[r["model"]]["n"].append(r["ndcg@20"])
        per_seed[r["model"]][r["seed"]] = (r["recall@20"], r["ndcg@20"])

    order = ["BPR", "NGCF", "MacridVAE", "LightGCN (=SRGL routing-OFF)",
             "SRGL detach=True (Ours)", "SRGL detach=False"]

    print(f"\n===== {args.dataset}: mean +/- std =====")
    for m in order:
        if m in agg:
            R, N = agg[m]["r"], agg[m]["n"]
            print(f"  {m:<30} Recall@20={np.mean(R):.4f}+/-{np.std(R):.4f}  "
                  f"NDCG@20={np.mean(N):.4f}+/-{np.std(N):.4f}  (n={len(R)})")

    # decoupling identity check
    dt = per_seed.get("SRGL detach=True (Ours)", {})
    ro = per_seed.get("LightGCN (=SRGL routing-OFF)", {})
    common = sorted(set(dt) & set(ro))
    if common:
        print("\n===== decoupling identity (detach=True vs routing-OFF) =====")
        all_match = True
        for s in common:
            a, b = dt[s], ro[s]
            match = abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6
            all_match &= match
            print(f"  seed {s}: detach=True {a[0]:.4f}/{a[1]:.4f}  "
                  f"routing-OFF {b[0]:.4f}/{b[1]:.4f}  -> "
                  f"{'IDENTICAL' if match else 'DIFFER'}")
        print(f"  VERDICT: {'exact identity holds on every seed' if all_match else 'MISMATCH'}")


if __name__ == "__main__":
    main()

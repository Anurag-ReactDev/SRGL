#!/usr/bin/env python
"""
run.py — reproduce the SRGL paper results.

Runs any subset of {baselines, SRGL variants} over the given seeds, under the
protocol in configs/<dataset>.yaml, and writes one JSON line per run to
results/results_<dataset>.jsonl (resumable: already-completed (model, seed) pairs
are skipped).

Examples
--------
  # MovieLens-1M full benchmark (Table II / Fig. 2)
  python run.py --dataset ml-1m --baselines --srgl --seeds 2020 2021 2022

  # Gowalla decoupling-identity check (Section V-B)
  python run.py --dataset gowalla --srgl --seeds 2020

SRGL variants that get run with --srgl:
  * SRGL detach=True (Ours)      -> route_detach=True
  * LightGCN (=SRGL routing-OFF) -> beta_align=0, gamma_div=0  (exact LightGCN)
  * SRGL detach=False            -> route_detach=False (coupled ablation)
"""

import argparse
import json
import os
import traceback

# Patches MUST be applied before importing recbole.
from recbole_patches import apply_patches
apply_patches()

import yaml
from recbole.quick_start import run_recbole
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from recbole.utils import init_seed, init_logger

from src.srgl import SRGL

BASELINES = ["BPR", "NGCF", "MacridVAE"]


def load_protocol(dataset):
    with open(f"configs/{dataset}.yaml") as f:
        return yaml.safe_load(f)


def _get(res, k1, k2):
    return res.get(k1, res.get(k2, 0.0))


def record(results_file, model, seed, out):
    """Append one result line, skipping duplicates (resume-safe)."""
    if os.path.exists(results_file):
        for line in open(results_file):
            r = json.loads(line)
            if r["model"] == model and r["seed"] == seed:
                return  # already done
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    with open(results_file, "a") as f:
        f.write(json.dumps({"model": model, "seed": seed,
                            "recall@20": out["recall@20"],
                            "ndcg@20": out["ndcg@20"]}) + "\n")


def run_builtin(model_name, dataset, protocol, seed):
    cfg = {**protocol, "seed": seed}
    if model_name == "MacridVAE":
        cfg["train_neg_sample_args"] = None   # VAE: no pairwise negative sampling
    res = run_recbole(model=model_name, dataset=dataset, config_dict=cfg)["test_result"]
    return {"recall@20": _get(res, "recall@20", "Recall@20"),
            "ndcg@20": _get(res, "ndcg@20", "NDCG@20")}


def run_srgl(dataset, protocol, overrides, seed):
    cfg = {**protocol, **overrides, "seed": seed}
    config = Config(model=SRGL, dataset=dataset, config_dict=cfg)
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    ds = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, ds)
    model = SRGL(config, train_data.dataset).to(config["device"])
    trainer = Trainer(config, model)                                  # ONE trainer
    trainer.fit(train_data, valid_data, saved=True, show_progress=False)
    res = trainer.evaluate(test_data, load_best_model=True, show_progress=False)
    return {"recall@20": _get(res, "recall@20", "Recall@20"),
            "ndcg@20": _get(res, "ndcg@20", "NDCG@20")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ml-1m", "gowalla"])
    ap.add_argument("--baselines", action="store_true", help="run BPR, NGCF, MacridVAE")
    ap.add_argument("--srgl", action="store_true", help="run SRGL variants + routing-OFF")
    ap.add_argument("--seeds", type=int, nargs="+", default=[2020, 2021, 2022])
    args = ap.parse_args()

    protocol = load_protocol(args.dataset)
    results_file = f"results/results_{args.dataset}.jsonl"

    jobs = []  # (label, callable(seed))
    if args.baselines:
        for m in BASELINES:
            jobs.append((m, lambda s, m=m: run_builtin(m, args.dataset, protocol, s)))
    if args.srgl:
        jobs += [
            ("SRGL detach=True (Ours)",
             lambda s: run_srgl(args.dataset, protocol, {"route_detach": True}, s)),
            ("LightGCN (=SRGL routing-OFF)",
             lambda s: run_srgl(args.dataset, protocol, {"beta_align": 0.0, "gamma_div": 0.0}, s)),
            ("SRGL detach=False",
             lambda s: run_srgl(args.dataset, protocol, {"route_detach": False}, s)),
        ]

    # resume: skip finished (model, seed)
    done = set()
    if os.path.exists(results_file):
        for line in open(results_file):
            r = json.loads(line)
            done.add((r["model"], r["seed"]))
    todo = [(lbl, fn, s) for lbl, fn in jobs for s in args.seeds if (lbl, s) not in done]
    print(f"Skipping {len(done)} completed runs. Running {len(todo)} now.")

    for lbl, fn, s in todo:
        try:
            out = fn(s)
            record(results_file, lbl, s, out)
            print(f"  [{lbl}] seed {s}: R@20={out['recall@20']:.4f} N@20={out['ndcg@20']:.4f}")
        except Exception as e:
            print(f"  [{lbl}] seed {s}: FAILED -> {str(e)[:160]}")
            traceback.print_exc()


if __name__ == "__main__":
    main()

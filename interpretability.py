#!/usr/bin/env python
"""
interpretability.py — reproduce the prototype-interpretability numbers in the paper
(Section V-D): prototype-vs-genre and prototype-vs-decade NMI / ARI / purity, each
against a random-assignment baseline, on MovieLens-1M.

Trains one SRGL detach=True model, assigns each item to its modal prototype (most
frequent argmax across its interactions), then compares that partition to the
ground-truth genre / release-decade partitions.

Usage:
  python interpretability.py --seed 2020
"""

import argparse
import collections
import os

import numpy as np
import pandas as pd

from recbole_patches import apply_patches
apply_patches()

import torch
import yaml
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from recbole.utils import init_seed, init_logger
from sklearn.metrics import (normalized_mutual_info_score as NMI,
                             adjusted_rand_score as ARI)

from src.srgl import SRGL


def purity(true, pred):
    clusters = collections.defaultdict(list)
    for t, p in zip(true, pred):
        clusters[p].append(t)
    correct = sum(collections.Counter(v).most_common(1)[0][1] for v in clusters.values())
    return correct / len(true)


@torch.no_grad()
def modal_prototype(model, dataset, device, batch=100_000):
    """Map each item id -> its most frequent argmax prototype across interactions."""
    model.eval()
    ua, ia = model.forward()
    inter = dataset.inter_matrix(form="coo")
    U = torch.as_tensor(inter.row, dtype=torch.long, device=device)
    I = torch.as_tensor(inter.col, dtype=torch.long, device=device)
    K = model.K
    counts = collections.defaultdict(lambda: np.zeros(K, dtype=np.int64))
    for s in range(0, U.numel(), batch):
        u, it = U[s:s + batch], I[s:s + batch]
        _, _, P = model._route(ua[u] * ia[it])
        pr = P.argmax(-1).cpu().numpy()
        itn = it.cpu().numpy()
        for j in range(len(itn)):
            counts[int(itn[j])][pr[j]] += 1
    return {i: int(c.argmax()) for i, c in counts.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2020)
    args = ap.parse_args()

    protocol = yaml.safe_load(open("configs/ml-1m.yaml"))
    cfg = {**protocol, "route_detach": True, "seed": args.seed}
    config = Config(model=SRGL, dataset="ml-1m", config_dict=cfg)
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    ds = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, ds)
    model = SRGL(config, train_data.dataset).to(config["device"])
    trainer = Trainer(config, model)
    trainer.fit(train_data, valid_data, saved=True, show_progress=False)
    res = trainer.evaluate(test_data, load_best_model=True, show_progress=False)
    print(f"detach=True seed {args.seed}: "
          f"R@20={res.get('recall@20', 0):.4f} N@20={res.get('ndcg@20', 0):.4f}")

    item_proto = modal_prototype(model, train_data.dataset, config["device"])

    # load genre + release year from the .item file, map external -> internal ids
    item_file = os.path.join(config["data_path"], "ml-1m", "ml-1m.item")
    dfm = pd.read_csv(item_file, sep="\t")
    idc = next(c for c in dfm.columns if c.split(":")[0] in ("item_id", "movie_id"))
    gc = next(c for c in dfm.columns if c.split(":")[0] in ("class", "genre", "genres"))
    yc = next((c for c in dfm.columns if c.split(":")[0] in ("release_year", "year")), None)
    iid = ds.iid_field

    item_genre, item_decade = {}, {}
    for _, r in dfm.iterrows():
        try:
            internal = int(ds.token2id(iid, str(r[idc])))
        except Exception:
            continue
        g = str(r[gc])
        item_genre[internal] = g.split(" ")[0] if g and g != "nan" else "UNK"
        if yc is not None:
            try:
                item_decade[internal] = (int(float(r[yc])) // 10) * 10
            except Exception:
                pass

    common = sorted(set(item_proto) & set(item_genre))
    pred = [item_proto[i] for i in common]
    gtru = [item_genre[i] for i in common]
    rng = np.random.default_rng(0)
    rand_nmi = np.mean([NMI(gtru, rng.permutation(pred)) for _ in range(20)])

    print("\n===== INTERPRETABILITY (RecBole decoupled model) =====")
    print(f"  GENRE : NMI={NMI(gtru, pred):.4f}  ARI={ARI(gtru, pred):.4f}  "
          f"purity={purity(gtru, pred):.4f}  random-NMI={rand_nmi:.4f}")

    if item_decade:
        dcom = [i for i in common if item_decade.get(i)]
        dpred = [item_proto[i] for i in dcom]
        dtru = [item_decade[i] for i in dcom]
        rand_dnmi = np.mean([NMI(dtru, rng.permutation(dpred)) for _ in range(20)])
        print(f"  DECADE: NMI={NMI(dtru, dpred):.4f}  ARI={ARI(dtru, dpred):.4f}  "
              f"purity={purity(dtru, dpred):.4f}  random-NMI={rand_dnmi:.4f}  (n={len(dcom)})")


if __name__ == "__main__":
    main()

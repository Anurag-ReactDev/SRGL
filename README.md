# SRGL: Hyperspherical Disentanglement for Graph-Based Collaborative Filtering via Decoupled Prototype Routing

Official implementation of **SRGL (Disentangled Sparse Relational Graph Learning)**, a hyperspherical
prototype-routing head that attaches to a standard LightGCN backbone. A stop-gradient operator keeps
the routing objective from reaching the ranking embeddings, so SRGL reproduces the LightGCN backbone's
ranking **exactly, by construction** — interpretability at zero ranking cost.

This repository reproduces every number in the paper.

## Key idea

SRGL runs two parallel tracks on a LightGCN backbone:

- **Structural track** — standard LightGCN (3-layer linear propagation with layer combination). This
  alone decides ranking.
- **Semantic track (decoupled routing head)** — intercepts a *stop-gradient copy* of the edge
  representation `sg(h_u ⊙ h_i)`, projects it into a routing space, and routes it to `K` trainable
  prototypes on a unit hypersphere via temperature-scaled cosine similarity.

Because the routing head reads a `detach()`-ed copy, **no gradient from the routing loss reaches the
ranking embeddings**. Setting `beta_align = gamma_div = 0` (routing-OFF) reduces the model to LightGCN
exactly; setting `route_detach = True` keeps the routing head active but gradient-isolated, giving the
identical ranking. This identity is verified to four decimal places, per seed, on both datasets (see
Results).

## Repository layout

```
.
├── src/
│   └── srgl.py              # SRGL model (RecBole GeneralRecommender)
├── configs/
│   ├── ml-1m.yaml           # MovieLens-1M protocol (3 seeds, full 300-epoch schedule)
│   └── gowalla.yaml         # Gowalla protocol (reduced schedule, identity check only)
├── run.py                   # Reproduction runner (baselines + SRGL variants)
├── recbole_patches.py       # Compatibility patches for PyTorch 2.x / NumPy 2.x / SciPy
├── requirements.txt
└── results/
    └── README.md            # Where the measured JSONL results are written
```

## Installation

```bash
python -m venv venv && source venv/bin/activate      # optional
pip install -r requirements.txt
```

The pinned versions matter: newer PyTorch (`weights_only=True` default), NumPy 2.x (removed
`np.float_`), and SciPy (removed `dok_matrix._update`) break RecBole 1.2.0 internals. `run.py` applies
`recbole_patches.py` before importing RecBole to work around these; if you use the exact pinned
versions in `requirements.txt`, the patches are a safety net.

## Datasets

- **MovieLens-1M** — downloaded automatically by RecBole. Interactions are binarized at `rating >= 3`.
- **Gowalla** — built from the public SNAP check-in release, 10-core filtered through RecBole. See
  `configs/gowalla.yaml` for the exact preprocessing.

Both use a **leave-one-out split** with **full-ranking** evaluation (score the held-out item against
the entire catalogue), random ordering (RO), and NDCG@20 as the validation metric.

## Reproducing the paper

**MovieLens-1M — full benchmark (3 seeds, Table II / Fig. 2):**

```bash
python run.py --dataset ml-1m --baselines --srgl --seeds 2020 2021 2022
```

This runs BPR, NGCF, MacridVAE, LightGCN (= SRGL routing-OFF), SRGL detach=True, and SRGL detach=False,
writing per-run results to `results/results_ml-1m.jsonl`.

**Gowalla — decoupling identity check (single seed, Section V-B):**

```bash
python run.py --dataset gowalla --srgl --seeds 2020
```

> **Note on Gowalla.** Because of its scale (121,866 items), Gowalla uses a reduced schedule (larger
> batch, up to 50 epochs, validation every 10) and a **single seed**. This configuration is used *only*
> to verify the decoupling identity (SRGL detach=True == routing-OFF), **not** as a ranking benchmark:
> the reduced schedule under-trains the deeper GNN baselines, so absolute Gowalla numbers reflect
> training budget rather than model quality.

## Results (measured, this code)

### MovieLens-1M — leave-one-out, full-ranking, mean ± std over 3 seeds

| Method                    | Recall@20         | NDCG@20           |
|---------------------------|-------------------|-------------------|
| BPR-MF                    | 0.2967 ± 0.0038   | 0.1380 ± 0.0023   |
| NGCF                      | 0.2998 ± 0.0049   | 0.1368 ± 0.0017   |
| MacridVAE                 | 0.2934 ± 0.0036   | 0.1348 ± 0.0023   |
| LightGCN (= routing-OFF)  | 0.3080 ± 0.0023   | 0.1432 ± 0.0020   |
| **SRGL (detach=True)**    | **0.3080 ± 0.0023** | **0.1432 ± 0.0020** |
| SRGL (detach=False)       | 0.3097 ± 0.0029   | 0.1448 ± 0.0038   |

**Decoupling identity (per seed):** SRGL detach=True equals routing-OFF exactly —
seed 2020: `0.3071 / 0.1404`, seed 2021: `0.3058 / 0.1449`, seed 2022: `0.3111 / 0.1442` for both.

**Coupling ablation:** detach=False is statistically indistinguishable from detach=True (NDCG
difference ≈ 0.4× pooled std). Coupling yields no measurable ranking benefit — decouple for the
guarantee, not because coupling hurts.

### Gowalla — decoupling identity (single seed)

SRGL detach=True and routing-OFF coincide exactly: both `Recall@20 = 0.1802`, `NDCG@20 = 0.0922`.
The guarantee holds on a second dataset two orders of magnitude larger and far sparser.

### Interpretability

Prototype–genre alignment is weak and above-chance (NMI ≈ 0.025 ± 0.006 vs. random 0.007; ARI ≈ 0).
This is a consequence of the decoupling: gradient isolation prevents the clustering objective from
shaping the embedding space, so prototypes reflect behavioural co-occurrence rather than clean semantic
categories — a ranking-safety / interpretability trade-off, reported honestly in the paper.

## Hyperparameters (all datasets unless noted)

| Parameter            | Value            |
|----------------------|------------------|
| embedding_size       | 64               |
| n_layers             | 3                |
| reg_weight (λ)       | 1e-4             |
| learning_rate        | 0.001            |
| optimizer            | Adam             |
| n_prototypes (K)     | 8                |
| routing_dim (d_r)    | 64               |
| tau (τ)              | 0.2              |
| beta_align (β)       | 0.005            |
| gamma_div (γ)        | 0.01             |
| train_batch_size     | 4096 (ML-1M) / 16384 (Gowalla) |
| epochs               | 300 (ML-1M) / 50 (Gowalla)     |

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{ponnada2026srgl,
  title     = {Hyperspherical Disentanglement for Graph-Based Collaborative Filtering via Decoupled Prototype Routing},
  author    = {Ponnada, Anurag Preetam and Nair, Lekshmi S},
  booktitle = {Proc. IEEE Conference (to appear)},
  year      = {2026}
}
```

## License

Released under the MIT License (see `LICENSE`).

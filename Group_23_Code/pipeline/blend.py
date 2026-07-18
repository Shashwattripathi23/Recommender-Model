"""Reciprocal Rank Fusion (RRF) blend + weight tuning.

Each model m contributes w_m / (k_rrf + rank) to every item it ranks.
Weights are tuned by coordinate ascent on the temporal val split.
"""
from collections import defaultdict

import numpy as np


def fuse(preds_by_model, weights, users, k_rrf=60, topn=50):
    fused = {}
    for u in users:
        scores = defaultdict(float)
        for model, w in weights.items():
            if w == 0:
                continue
            for rank, it in enumerate(preds_by_model[model].get(u, [])):
                scores[it] += w / (k_rrf + rank + 1)
        fused[u] = sorted(scores, key=scores.get, reverse=True)[:topn]
    return fused


def recall_at_10(preds, targets, users):
    return float(np.mean([
        len(set(preds[u][:10]) & targets[u]) / len(targets[u]) for u in users
    ]))


def tune_weights(preds_by_model, val_targets, models,
                 grid=(0.0, 0.5, 1.0, 2.0, 4.0), k_rrf=60, rounds=2, verbose=True):
    """Coordinate ascent on val Recall@10. Returns (weights, best_val)."""
    users = list(val_targets.keys())
    weights = {m: 1.0 for m in models}

    def score(w):
        return recall_at_10(fuse(preds_by_model, w, users, k_rrf, topn=10), val_targets, users)

    best = score(weights)
    for r in range(rounds):
        for m in models:
            cur, cur_best = weights[m], best
            for g in grid:
                weights[m] = g
                s = score(weights)
                if s > cur_best:
                    cur_best, cur = s, g
            weights[m] = cur
            best = cur_best
        if verbose:
            print(f"  round {r}: val_recall@10={best:.4f}  weights={ {m: round(w,2) for m,w in weights.items()} }")
    return weights, best

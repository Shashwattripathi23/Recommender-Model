"""Offline Recall@K harness, scored against test.csv future items."""
import numpy as np
import torch


def recall_at_k(pred, relevant, k):
    if not relevant:
        return 0.0
    return len(set(pred[:k]) & relevant) / len(relevant)


def hit_at_k(pred, relevant, k):
    return 1.0 if set(pred[:k]) & relevant else 0.0


def evaluate(predictions, targets, k=10):
    """Mean Recall@K, HR@K and coverage."""
    recalls, hits, covered = [], [], 0
    for user_id, relevant in targets.items():
        pred = predictions.get(user_id, [])
        if pred:
            covered += 1
        recalls.append(recall_at_k(pred, relevant, k))
        hits.append(hit_at_k(pred, relevant, k))
    n = len(targets)
    return {
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"hr@{k}": float(np.mean(hits)) if hits else 0.0,
        "n_users": n,
        "coverage": covered / n if n else 0.0,
    }


def recall_at_k_factors(U, I, targets, seen, user2idx, k=10, bias=None,
                        n_eval=4000, batch=2048):

    users = list(targets.keys())
    if n_eval and len(users) > n_eval:
        users = users[:n_eval]
    recalls = []
    with torch.no_grad():
        for b in range(0, len(users), batch):
            bu = users[b:b + batch]
            uidx = torch.tensor([user2idx[u] for u in bu], device=U.device)
            scores = U[uidx] @ I.t()
            if bias is not None:
                scores = scores + bias
            for row, user_id in zip(scores, bu):
                s = seen.get(user_id)
                if s:
                    row[list(s)] = float("-inf")
                top = torch.topk(row, k).indices.cpu().tolist()
                rel = targets[user_id]
                recalls.append(len(set(top) & rel) / len(rel))
    return float(np.mean(recalls)) if recalls else 0.0


def report(name, predictions, data, k=10):
    pub = evaluate(predictions, data.eval_public, k)
    allt = evaluate(predictions, data.eval_all, k)
    print(f"\n=== {name} ===")
    print(f"  public (scored∩test, ~public LB)  Recall@{k}={pub[f'recall@{k}']:.4f}  "
          f"HR@{k}={pub[f'hr@{k}']:.4f}  users={pub['n_users']}  cov={pub['coverage']:.2f}")
    print(f"  all test users (less noisy)       Recall@{k}={allt[f'recall@{k}']:.4f}  "
          f"HR@{k}={allt[f'hr@{k}']:.4f}  users={allt['n_users']}  cov={allt['coverage']:.2f}")
    return pub, allt

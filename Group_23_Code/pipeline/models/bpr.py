"""BPR matrix factorization"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..evaluation import recall_at_k_factors


def pick_device(device=None):
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _BPRMF(nn.Module):
    def __init__(self, n_users, n_items, dim):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        self.item_bias = nn.Embedding(n_items, 1)
        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.item_emb.weight, std=0.01)
        nn.init.zeros_(self.item_bias.weight)

    def score(self, u, i):
        return (self.user_emb(u) * self.item_emb(i)).sum(-1) + self.item_bias(i).squeeze(-1)


class BPR:
    def __init__(self, dim=64, epochs=40, lr=0.01, reg=1e-5,
                 batch_size=8192, device=None, seed=42, verbose=True):
        self.dim, self.epochs, self.lr, self.reg = dim, epochs, lr, reg
        self.batch_size, self.seed, self.verbose = batch_size, seed, verbose
        self.device = pick_device(device)

    def fit(self, data, val_targets=None, eval_every=3, patience=4):
        self.data = data
        torch.manual_seed(self.seed)

        # All observed (user_idx, item_idx) positives from train.
        pos = np.array(
            [(data.user2idx[u], it) for u, seq in data.sequences.items() for it in seq],
            dtype=np.int64,
        )
        n = len(pos)
        model = _BPRMF(data.n_users, data.n_items, self.dim).to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.reg)
        pos_t = torch.from_numpy(pos).to(self.device)

        self.best_val, self.best_epoch = -1.0, self.epochs - 1
        best = None
        bad = 0

        for epoch in range(self.epochs):
            model.train()
            perm = torch.randperm(n, device=self.device)
            total = 0.0
            for b in range(0, n, self.batch_size):
                idx = perm[b:b + self.batch_size]
                u = pos_t[idx, 0]
                i = pos_t[idx, 1]
                j = torch.randint(data.n_items, (len(idx),), device=self.device)  # uniform negatives
                diff = model.score(u, i) - model.score(u, j)
                loss = -F.logsigmoid(diff).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)

            log = f"  epoch {epoch:3d}  bpr_loss={total / n:.4f}"
            if val_targets is not None and (epoch % eval_every == 0 or epoch == self.epochs - 1):
                model.eval()
                U = model.user_emb.weight.detach()
                I = model.item_emb.weight.detach()
                bvec = model.item_bias.weight.detach().squeeze(-1)
                vr = recall_at_k_factors(U, I, val_targets, data.seen, data.user2idx, k=10, bias=bvec)
                log += f"  val_recall@10={vr:.4f}"
                if vr > self.best_val:
                    self.best_val, self.best_epoch = vr, epoch
                    best = (U.clone(), I.clone(), bvec.clone())
                    bad = 0
                else:
                    bad += 1
                if self.verbose:
                    print(log)
                if bad >= patience:
                    print(f"  early stop at epoch {epoch} (best={self.best_val:.4f} @ {self.best_epoch})")
                    break
            elif self.verbose and (epoch % 5 == 0 or epoch == self.epochs - 1):
                print(log)

        model.eval()
        if best is not None:
            self._U, self._I, self._b = best
        else:
            self._U = model.user_emb.weight.detach()
            self._I = model.item_emb.weight.detach()
            self._b = model.item_bias.weight.detach().squeeze(-1)
        return self

    @torch.no_grad()
    def recommend(self, users, n=50, batch_size=2048):
        users = list(users)
        preds = {}
        for b in range(0, len(users), batch_size):
            batch = users[b:b + batch_size]
            uidx = torch.tensor([self.data.user2idx[u] for u in batch], device=self.device)
            scores = self._U[uidx] @ self._I.t() + self._b           # (B, n_items)
            for row, user_id in zip(scores, batch):
                seen = self.data.seen.get(user_id)
                if seen:
                    row[list(seen)] = float("-inf")
                top = torch.topk(row, n).indices.cpu().tolist()
                preds[user_id] = top
        return preds

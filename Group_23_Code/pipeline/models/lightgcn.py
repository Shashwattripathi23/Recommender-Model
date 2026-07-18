"""LightGCN"""
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..evaluation import recall_at_k_factors


def pick_device(device=None):
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_norm_adj(data):
    n_u, n_i = data.n_users, data.n_items
    N = n_u + n_i
    u_nodes, i_nodes = [], []
    for user_id, seq in data.sequences.items():
        uidx = data.user2idx[user_id]
        u_nodes.extend([uidx] * len(seq))
        i_nodes.extend([n_u + it for it in seq])
    u_nodes = np.asarray(u_nodes)
    i_nodes = np.asarray(i_nodes)
    rows = np.concatenate([u_nodes, i_nodes])          # both directions
    cols = np.concatenate([i_nodes, u_nodes])
    A = sp.coo_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(N, N))

    deg = np.asarray(A.sum(1)).ravel()
    dinv = np.zeros_like(deg)
    nz = deg > 0
    dinv[nz] = np.power(deg[nz], -0.5)
    D = sp.diags(dinv)
    Ahat = (D @ A @ D).tocoo()

    idx = torch.tensor(np.vstack([Ahat.row, Ahat.col]), dtype=torch.long)
    val = torch.tensor(Ahat.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(idx, val, (N, N)).coalesce()


class _LightGCN(nn.Module):
    def __init__(self, n_users, n_items, dim, n_layers):
        super().__init__()
        self.n_users, self.n_items, self.n_layers = n_users, n_items, n_layers
        self.emb = nn.Embedding(n_users + n_items, dim)
        nn.init.normal_(self.emb.weight, std=0.1)

    def propagate(self, adj):
        x = self.emb.weight
        out = [x]
        for _ in range(self.n_layers):
            x = torch.sparse.mm(adj, x)
            out.append(x)
        e = torch.stack(out, dim=0).mean(dim=0)
        return e[:self.n_users], e[self.n_users:]


class LightGCN:
    def __init__(self, dim=64, n_layers=3, epochs=60, lr=1e-3, reg=1e-4,
                 batch_size=8192, device=None, seed=42, verbose=True):
        self.dim, self.n_layers, self.epochs = dim, n_layers, epochs
        self.lr, self.reg, self.batch_size = lr, reg, batch_size
        self.seed, self.verbose = seed, verbose
        self.device = pick_device(device)

    def fit(self, data, val_targets=None, eval_every=3, patience=4):
        self.data = data
        torch.manual_seed(self.seed)

        adj = build_norm_adj(data).to(self.device)
        pos = np.array(
            [(data.user2idx[u], it) for u, seq in data.sequences.items() for it in seq],
            dtype=np.int64,
        )
        n = len(pos)
        pos_t = torch.from_numpy(pos).to(self.device)

        model = _LightGCN(data.n_users, data.n_items, self.dim, self.n_layers).to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)

        self.best_val, self.best_epoch = -1.0, self.epochs - 1
        best_U = best_I = None
        bad = 0

        for epoch in range(self.epochs):
            model.train()
            perm = torch.randperm(n, device=self.device)
            total = 0.0
            for b in range(0, n, self.batch_size):
                idx = perm[b:b + self.batch_size]
                u = pos_t[idx, 0]
                i = pos_t[idx, 1]
                j = torch.randint(data.n_items, (len(idx),), device=self.device)

                U, I = model.propagate(adj)
                x_ui = (U[u] * I[i]).sum(-1)
                x_uj = (U[u] * I[j]).sum(-1)
                bpr = -F.logsigmoid(x_ui - x_uj).mean()

                e = model.emb.weight
                reg = (e[u].pow(2).sum() + e[data.n_users + i].pow(2).sum()
                       + e[data.n_users + j].pow(2).sum()) / len(idx)
                loss = bpr + self.reg * reg

                opt.zero_grad()
                loss.backward()
                opt.step()
                total += bpr.item() * len(idx)

            log = f"  epoch {epoch:3d}  bpr_loss={total / n:.4f}"
            if val_targets is not None and (epoch % eval_every == 0 or epoch == self.epochs - 1):
                model.eval()
                with torch.no_grad():
                    U, I = model.propagate(adj)
                vr = recall_at_k_factors(U, I, val_targets, data.seen, data.user2idx, k=10)
                log += f"  val_recall@10={vr:.4f}"
                if vr > self.best_val:
                    self.best_val, self.best_epoch = vr, epoch
                    best_U, best_I = U.detach().clone(), I.detach().clone()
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
        with torch.no_grad():
            U, I = model.propagate(adj)
            U, I = U.detach(), I.detach()
        self._U = best_U if best_U is not None else U
        self._I = best_I if best_I is not None else I
        return self

    @torch.no_grad()
    def recommend(self, users, n=50, batch_size=2048):
        users = list(users)
        preds = {}
        for b in range(0, len(users), batch_size):
            batch = users[b:b + batch_size]
            uidx = torch.tensor([self.data.user2idx[u] for u in batch], device=self.device)
            scores = self._U[uidx] @ self._I.t()
            for row, user_id in zip(scores, batch):
                seen = self.data.seen.get(user_id)
                if seen:
                    row[list(seen)] = float("-inf")
                preds[user_id] = torch.topk(row, n).indices.cpu().tolist()
        return preds

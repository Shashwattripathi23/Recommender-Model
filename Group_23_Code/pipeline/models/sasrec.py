"""SASRec"""
from functools import partial

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..datasets import NextItemDataset, left_pad_collate


def pick_device(device=None):
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _SASRec(nn.Module):
    def __init__(self, n_items, max_len, dim=64, n_blocks=2, n_heads=2, dropout=0.2):
        super().__init__()
        self.n_items = n_items
        self.pad_idx = n_items
        self.max_len = max_len
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=n_items)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=n_heads, dim_feedforward=4 * dim,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_blocks)
        self.last_norm = nn.LayerNorm(dim)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.zeros_(self.item_emb.weight[self.pad_idx])
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def seq_repr(self, seq):
        B, L = seq.shape
        pos = torch.arange(L, device=seq.device).unsqueeze(0).expand(B, L)
        x = self.dropout(self.item_emb(seq) + self.pos_emb(pos))
        pad_mask = seq == self.pad_idx                                   # True = pad key
        causal = torch.triu(torch.ones(L, L, device=seq.device, dtype=torch.bool), 1)
        h = self.encoder(x, mask=causal, src_key_padding_mask=pad_mask)
        return self.last_norm(h)[:, -1, :]                              # most-recent position

    def logits(self, seq):
        return self.seq_repr(seq) @ self.item_emb.weight[:self.n_items].t()


class SASRec:
    def __init__(self, dim=64, n_blocks=2, n_heads=2, dropout=0.2, max_len=50,
                 epochs=60, lr=1e-3, reg=1e-5, batch_size=256, device=None,
                 seed=42, verbose=True):
        self.cfg = dict(dim=dim, n_blocks=n_blocks, n_heads=n_heads, dropout=dropout)
        self.max_len, self.epochs, self.lr, self.reg = max_len, epochs, lr, reg
        self.batch_size, self.seed, self.verbose = batch_size, seed, verbose
        self.device = pick_device(device)

    def fit(self, data, val_targets=None, eval_every=2, patience=5):
        self.data = data
        torch.manual_seed(self.seed)

        ds = NextItemDataset(list(data.sequences.values()), max_len=self.max_len,
                             random_window=True, seed=self.seed)
        collate = partial(left_pad_collate, max_len=self.max_len, pad_id=data.n_items)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, collate_fn=collate)

        net = _SASRec(data.n_items, self.max_len, **self.cfg).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.reg)
        ce = nn.CrossEntropyLoss()
        self.net = net

        self.best_val, self.best_epoch, best_state, bad = -1.0, self.epochs - 1, None, 0
        for epoch in range(self.epochs):
            net.train()
            total, nb = 0.0, 0
            for seq, target in loader:
                seq, target = seq.to(self.device), target.to(self.device)
                loss = ce(net.logits(seq), target)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()
                nb += 1
            log = f"  epoch {epoch:3d}  ce_loss={total / nb:.4f}"
            if val_targets is not None and (epoch % eval_every == 0 or epoch == self.epochs - 1):
                vr = self._val_recall(val_targets)
                log += f"  val_recall@10={vr:.4f}"
                if vr > self.best_val:
                    self.best_val, self.best_epoch = vr, epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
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

        if best_state is not None:
            net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        return self

    @torch.no_grad()
    def _val_recall(self, val_targets, n_eval=3000):
        users = list(val_targets.keys())[:n_eval]
        preds = self._predict(users, n=10)
        return float(np.mean([
            len(set(preds[u]) & val_targets[u]) / len(val_targets[u]) for u in users
        ]))

    @torch.no_grad()
    def _predict(self, users, n=50, batch_size=512):
        self.net.eval()
        item_w = self.net.item_emb.weight[:self.data.n_items]
        preds = {}
        for b in range(0, len(users), batch_size):
            bu = users[b:b + batch_size]
            seqs = []
            for u in bu:
                hist = self.data.sequences.get(u, [])[-self.max_len:]
                pad = self.max_len - len(hist)
                seqs.append([self.net.pad_idx] * pad + list(hist))
            seq_t = torch.tensor(seqs, dtype=torch.long, device=self.device)
            scores = self.net.seq_repr(seq_t) @ item_w.t()
            for row, u in zip(scores, bu):
                seen = self.data.seen.get(u)
                if seen:
                    row[list(seen)] = float("-inf")
                preds[u] = torch.topk(row, n).indices.cpu().tolist()
        return preds

    def recommend(self, users, n=50):
        return self._predict(list(users), n=n)

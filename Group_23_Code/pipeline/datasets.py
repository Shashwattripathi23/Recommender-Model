"""Next-item training dataset with random-window augmentation."""
import random

import torch
from torch.utils.data import Dataset, DataLoader
from functools import partial
from .config import MAX_LEN, set_seed
from .data import prepare_data


class NextItemDataset(Dataset):
    def __init__(self, sequences, max_len=50, min_history=1,
                 random_window=True, seed=None):
        """
        sequences: iterable of per-user chronological item-index lists (TRAIN only).
        max_len: histories are left-truncated to at most this many items.
        min_history: smallest augmented history length (>=1).
        random_window: if True, re-sample the window each __getitem__, if False,
                       use the full history (left-truncated to max_len) - eval mode.
        """
        self.max_len = max_len
        self.min_history = max(1, min_history)
        self.random_window = random_window
        self._rng = random.Random(seed)

        # (sequence, target_position) for every position with non-empty history.
        self.examples = []
        for seq in sequences:
            for t in range(1, len(seq)):
                self.examples.append((seq, t))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        seq, t = self.examples[idx]
        target = seq[t]
        history = seq[:t]                      # everything strictly before target

        if self.random_window and len(history) > self.min_history:
            new_len = self._rng.randint(self.min_history, len(history))
            history = history[len(history) - new_len:]   # window ending at t-1

        history = history[-self.max_len:]
        return history, target


def left_pad_collate(batch, max_len, pad_id):
    """Left-pad histories to a fixed max_len. Returns (seqs [B, max_len], targets [B])."""
    seqs, targets = [], []
    for history, target in batch:
        history = list(history[-max_len:])
        pad = max_len - len(history)
        seqs.append([pad_id] * pad + history)
        targets.append(target)
    return (torch.tensor(seqs, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long))


if __name__ == "__main__":
    set_seed()
    data = prepare_data()
    data.describe()

    seqs = list(data.sequences.values())
    ds = NextItemDataset(seqs, max_len=MAX_LEN, random_window=True, seed=0)
    print(f"\n#users={len(seqs)}  #train examples (next-item pairs)={len(ds):,}")

    demo = next(i for i in range(len(ds)) if len(ds.examples[i][0][:ds.examples[i][1]]) >= 5)
    full_seq, t = ds.examples[demo]
    print(f"\nExample {demo}: full history len={t}, target={full_seq[t]}")
    print("Random windows over 5 accesses (lengths should vary):")
    for _ in range(5):
        hist, tgt = ds[demo]
        print(f"  len={len(hist):>2}  history={hist}  -> target={tgt}")

    collate = partial(left_pad_collate, max_len=MAX_LEN, pad_id=data.n_items)
    loader = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate)
    x, y = next(iter(loader))
    print(f"\nBatch: seqs={tuple(x.shape)} (pad_id={data.n_items})  targets={tuple(y.shape)}")
    print("first padded row:", x[0].tolist())

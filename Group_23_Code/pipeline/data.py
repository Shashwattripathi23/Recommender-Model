"""
Data preparation and loading.
"""
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from . import config


@dataclass
class Data:
    train: pd.DataFrame                     # raw train interactions
    item2idx: dict                          # original item_id - 0-based idx
    idx2item: dict                          # idx - original item_id
    user2idx: dict                          # original user_id - 0-based idx
    n_items: int
    n_users: int
    sequences: dict = field(repr=False)     # user_id - [item_idx] chronological (train)
    seen: dict = field(repr=False)          # user_id - set(item_idx) (train)
    popularity: list = field(repr=False)    # all item_idx sorted by train freq desc
    sample_users: list = field(repr=False)  # scored user_ids, in sample_submission order
    eval_all: dict = field(repr=False)      # user_id - set(item_idx) future (all test users)
    eval_public: dict = field(repr=False)   # user_id - set(item_idx) future (scored users)

    def describe(self):
        print(f"items={self.n_items}  users={self.n_users}")
        print(f"train interactions={len(self.train)}  "
              f"users-with-seq={len(self.sequences)}")
        print(f"eval cohorts: all_test={len(self.eval_all)} users  "
              f"public(scored∩test)={len(self.eval_public)} users")
        print(f"scored users (sample_submission)={len(self.sample_users)}")


def load_interactions(path):
    df = pd.read_csv(path, usecols=["item_id", "user_id", "timestamp"])
    return df.astype({"item_id": "int64", "user_id": "int64", "timestamp": "int64"})


def build_id_maps(train):
    items = sorted(train["item_id"].unique().tolist())
    users = sorted(train["user_id"].unique().tolist())
    item2idx = {it: i for i, it in enumerate(items)}
    idx2item = {i: it for it, i in item2idx.items()}
    user2idx = {u: i for i, u in enumerate(users)}
    return item2idx, idx2item, user2idx


def build_user_sequences(train, item2idx):
    """Per user: chronological item indices, duplicates dropped keeping first."""
    df = train.copy()
    df["iidx"] = df["item_id"].map(item2idx)
    df = df.dropna(subset=["iidx"])
    df["iidx"] = df["iidx"].astype("int64")
    df = df.sort_values(["user_id", "timestamp", "iidx"], kind="mergesort")

    sequences = {}
    for user_id, group in df.groupby("user_id", sort=False):
        seen, ordered = set(), []
        for it in group["iidx"].tolist():
            if it not in seen:
                ordered.append(it)
                seen.add(it)
        sequences[user_id] = ordered
    return sequences


def compute_popularity(train, item2idx, n_items):
    """All item indices sorted by descending train frequency (stable ties)."""
    counts = pd.Series(0, index=range(n_items), dtype="int64")
    vc = train["item_id"].map(item2idx).dropna().astype("int64").value_counts()
    counts.loc[vc.index] = vc.values
    return counts.sort_values(ascending=False, kind="mergesort").index.tolist()


def load_eval_targets(test, item2idx, restrict_users=None):
    """Items absent from train (none, per our analysis) are dropped"""
    df = test.copy()
    df["iidx"] = df["item_id"].map(item2idx)
    df = df.dropna(subset=["iidx"])
    df["iidx"] = df["iidx"].astype("int64")
    if restrict_users is not None:
        df = df[df["user_id"].isin(restrict_users)]
    return {u: set(v) for u, v in df.groupby("user_id")["iidx"].apply(set).items()}


def _popularity_from_sequences(sequences, n_items):
    counts = np.zeros(n_items, dtype=np.int64)
    for seq in sequences.values():
        for it in seq:
            counts[it] += 1
    return np.argsort(-counts, kind="mergesort").tolist()


def internal_split(data):
    """Leave-last-out (by time) on TRAIN, for model selection / early stopping.
    """
    dev_seqs, val = {}, {}
    for user_id, seq in data.sequences.items():
        if len(seq) >= 2:
            dev_seqs[user_id] = seq[:-1]
            val[user_id] = {seq[-1]}
        else:
            dev_seqs[user_id] = list(seq)        # too short to hold one out
    dev_seen = {u: set(s) for u, s in dev_seqs.items()}
    scored = set(data.sample_users)
    return replace(
        data,
        sequences=dev_seqs,
        seen=dev_seen,
        popularity=_popularity_from_sequences(dev_seqs, data.n_items),
        eval_all=val,
        eval_public={u: t for u, t in val.items() if u in scored},
    )


def time_split(data, q=0.9, novel_only=True):
    """Temporal internal validation.
    """
    df = data.train
    cutoff = df["timestamp"].quantile(q)
    dev_df = df[df["timestamp"] <= cutoff]
    val_df = df[df["timestamp"] > cutoff]

    dev_seqs = build_user_sequences(dev_df, data.item2idx)
    dev_seen = {u: set(s) for u, s in dev_seqs.items()}

    vd = val_df.copy()
    vd["iidx"] = vd["item_id"].map(data.item2idx)
    vd = vd.dropna(subset=["iidx"])
    vd["iidx"] = vd["iidx"].astype("int64")
    val = {}
    for user_id, group in vd.groupby("user_id"):
        if user_id not in dev_seqs:                 # need dev history to be predictable
            continue
        items = set(group["iidx"])
        if novel_only:
            items = items - dev_seen.get(user_id, set())
        if items:
            val[user_id] = items

    scored = set(data.sample_users)
    return replace(
        data,
        sequences=dev_seqs,
        seen=dev_seen,
        popularity=_popularity_from_sequences(dev_seqs, data.n_items),
        eval_all=val,
        eval_public={u: t for u, t in val.items() if u in scored},
    )


def prepare_data(train_csv=None, test_csv=None, sample_sub_csv=None):
    train_csv = train_csv or config.TRAIN_CSV
    test_csv = test_csv or config.TEST_CSV
    sample_sub_csv = sample_sub_csv or config.SAMPLE_SUB_CSV

    train = load_interactions(train_csv)
    test = load_interactions(test_csv)
    sample_users = pd.read_csv(sample_sub_csv, usecols=["user_id"])["user_id"].tolist()

    item2idx, idx2item, user2idx = build_id_maps(train)
    n_items, n_users = len(item2idx), len(user2idx)

    sequences = build_user_sequences(train, item2idx)
    seen = {u: set(seq) for u, seq in sequences.items()}
    popularity = compute_popularity(train, item2idx, n_items)

    eval_all = load_eval_targets(test, item2idx)
    eval_public = load_eval_targets(test, item2idx, restrict_users=set(sample_users))

    return Data(
        train=train, item2idx=item2idx, idx2item=idx2item, user2idx=user2idx,
        n_items=n_items, n_users=n_users, sequences=sequences, seen=seen,
        popularity=popularity, sample_users=sample_users,
        eval_all=eval_all, eval_public=eval_public,
    )

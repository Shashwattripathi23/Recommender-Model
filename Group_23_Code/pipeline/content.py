"""
Build a text blob per item from item_meta.csv and encode with Sentence-T5.
Zero vector for items with no metadata.
"""
import ast
import os
import hashlib

import numpy as np
import pandas as pd

from . import config

from sentence_transformers import SentenceTransformer
import torch


def _as_list(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str) and value.strip():
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return [str(v) for v in parsed]
            return [str(parsed)]
        except (ValueError, SyntaxError):
            return [value.strip()]
    return []


def build_item_text(row, max_chars=1200):
    parts = []
    title = row.get("title")
    if isinstance(title, str) and title.strip():
        parts.append(f"Title: {title.strip()}")
    cats = _as_list(row.get("categories"))
    if cats:
        parts.append("Categories: " + " > ".join(cats))
    main_cat = row.get("main_category")
    if isinstance(main_cat, str) and main_cat.strip():
        parts.append(f"Category: {main_cat.strip()}")
    store = row.get("store")
    if isinstance(store, str) and store.strip():
        parts.append(f"Brand: {store.strip()}")
    price = row.get("price")
    if price is not None and not (isinstance(price, float) and np.isnan(price)):
        parts.append(f"Price: {price}")
    feats = _as_list(row.get("features"))
    if feats:
        parts.append("Features: " + "; ".join(feats))
    desc = _as_list(row.get("description"))
    if desc:
        parts.append("Description: " + " ".join(desc))
    text = " | ".join(parts) if parts else "Unknown item"
    return text[:max_chars]


def build_item_texts(data, meta_csv=None):
    """Return a list of length n_items: text per item index (placeholder if no meta)."""
    meta_csv = meta_csv or config.META_CSV
    meta = pd.read_csv(meta_csv)
    meta = meta[meta["item_id"].isin(data.item2idx.keys())].drop_duplicates("item_id")

    texts = ["Unknown item"] * data.n_items
    for row in meta.to_dict("records"):
        idx = data.item2idx[row["item_id"]]
        texts[idx] = build_item_text(row)
    covered = sum(1 for t in texts if t != "Unknown item")
    print(f"item text: {covered}/{data.n_items} items have metadata "
          f"({100 * covered / data.n_items:.1f}%)")
    return texts


def compute_or_load_embeddings(texts, model_name="sentence-transformers/sentence-t5-base",
                               batch_size=64, normalize=True, cache_path=None):
    """Encode item texts with Sentence-T5; cache by (model, text-content) key."""
    cache_path = cache_path or os.path.join(config.OUT_DIR, "embeddings", "content_st5.npz")
    key = hashlib.md5(("||".join(texts) + model_name + str(normalize)).encode()).hexdigest()

    if os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        if str(cached.get("key")) == key:
            print(f"loaded cached embeddings {cached['emb'].shape} from {cache_path}")
            return cached["emb"]

    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"encoding {len(texts)} item texts with {model_name} on {device} ...")
    model = SentenceTransformer(model_name, device=device)
    emb = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                       convert_to_numpy=True, normalize_embeddings=normalize).astype(np.float32)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(cache_path, emb=emb, key=np.array(key))
    print(f"saved embeddings {emb.shape} -> {cache_path}")
    return emb

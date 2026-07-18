"""Unified model runner supporting all recommender baselines.
python run_model.py --model {model_name}
"""
import argparse
import os

from pipeline import config
from pipeline.content import build_item_texts, compute_or_load_embeddings
from pipeline.data import prepare_data, time_split
from pipeline.evaluation import report
from pipeline.models.bpr import BPR
from pipeline.models.content_knn import ContentRec
from pipeline.models.itemknn import ItemKNN
from pipeline.models.lightgcn import LightGCN
from pipeline.models.sasrec import SASRec
from pipeline.submission import write_submission


def topk_unseen(popularity, seen, n):
    """First n popularity items not already seen by the user (early-stop)."""
    out = []
    for it in popularity:
        if it not in seen:
            out.append(it)
            if len(out) == n:
                break
    return out


def predict_popularity(user_ids, data, buffer=50):
    """Same popularity ranking for everyone, minus each user's train-seen items."""
    return {u: topk_unseen(data.popularity, data.seen.get(u, set()), buffer)
            for u in user_ids}


def run_popularity(data):
    print("\n[popularity baseline]")
    users = set(data.eval_all) | set(data.sample_users)
    preds = predict_popularity(users, data)

    report("Popularity (most-popular, seen-filtered)", preds, data, k=config.K)
    write_submission(os.path.join(config.OUT_DIR, "submission_popularity.csv"),
                     preds, data, k=config.K)


def run_itemknn(data):
    print("\n[item-knn baseline]")
    model = ItemKNN(topk=200, shrink=100.0).fit(data)
    users = set(data.eval_all) | set(data.sample_users)
    preds = model.recommend(users, n=50)

    report("ItemKNN (cosine, topk=200, shrink=100)", preds, data, k=config.K)
    write_submission(os.path.join(config.OUT_DIR, "submission_itemknn.csv"),
                     preds, data, k=config.K)


def run_content(data):
    print("\n[content-based baseline]")
    texts = build_item_texts(data)
    emb = compute_or_load_embeddings(texts)

    model = ContentRec(emb).fit(data)
    users = set(data.eval_all) | set(data.sample_users)
    preds = model.recommend(users, n=50)

    report("Content (Sentence-T5, history centroid)", preds, data, k=config.K)
    write_submission(os.path.join(config.OUT_DIR, "submission_content.csv"),
                     preds, data, k=config.K)


def run_bpr(data):
    print("\n[bpr baseline]")
    HP = dict(dim=64, lr=0.01, reg=1e-5)

    # Phase 1: select #epochs on a TEMPORAL internal validation split
    print("[selection on time-split val]")
    dev = time_split(data, q=0.9)
    sel = BPR(epochs=70, **HP).fit(dev, val_targets=dev.eval_all, patience=6)
    print(f"[selection] best internal-val Recall@10={sel.best_val:.4f} @ epoch {sel.best_epoch}")

    # Phase 2: retrain on full train for the chosen #epochs, then gauge on test.
    print("[final refit on full train]")
    final = BPR(epochs=sel.best_epoch + 1, **HP).fit(data)
    users = set(data.eval_all) | set(data.sample_users)
    preds = final.recommend(users, n=50)

    report(f"BPR-MF (early-stopped @ {sel.best_epoch + 1} epochs)", preds, data, k=config.K)
    write_submission(os.path.join(config.OUT_DIR, "submission_bpr.csv"),
                     preds, data, k=config.K)


def run_lightgcn(data):
    print("\n[lightgcn baseline]")
    HP = dict(dim=64, n_layers=3, lr=1e-3, reg=1e-4)

    # Phase 1: select #epochs on a TEMPORAL internal validation split
    print("[selection on time-split val]")
    dev = time_split(data, q=0.9)
    sel = LightGCN(epochs=100, **HP).fit(dev, val_targets=dev.eval_all, patience=6)
    print(f"[selection] best internal-val Recall@10={sel.best_val:.4f} @ epoch {sel.best_epoch}")

    # Phase 2: retrain on full train for the chosen #epochs, then gauge on test.
    print("[final refit on full train]")
    final = LightGCN(epochs=sel.best_epoch + 1, **HP).fit(data)
    users = set(data.eval_all) | set(data.sample_users)
    preds = final.recommend(users, n=50)

    report(f"LightGCN (early-stopped @ {sel.best_epoch + 1} epochs)", preds, data, k=config.K)
    write_submission(os.path.join(config.OUT_DIR, "submission_lightgcn.csv"),
                     preds, data, k=config.K)


def run_sasrec(data):
    print("\n[sasrec baseline]")
    HP = dict(dim=64, n_blocks=2, n_heads=2, dropout=0.2, max_len=50, lr=1e-3,
              reg=1e-5, batch_size=512)

    # Phase 1: select #epochs on the temporal val split.
    print("[selection on time-split val]")
    dev = time_split(data, q=0.9)
    sel = SASRec(epochs=50, **HP).fit(dev, val_targets=dev.eval_all, eval_every=2, patience=5)
    print(f"[selection] best internal-val Recall@10={sel.best_val:.4f} @ epoch {sel.best_epoch}")

    # Phase 2: retrain on full train for the chosen #epochs, gauge on test.
    print("[final refit on full train]")
    final = SASRec(epochs=sel.best_epoch + 1, **HP).fit(data)
    users = set(data.eval_all) | set(data.sample_users)
    preds = final.recommend(users, n=50)

    report(f"SASRec (early-stopped @ {sel.best_epoch + 1} epochs)", preds, data, k=config.K)
    write_submission(os.path.join(config.OUT_DIR, "submission_sasrec.csv"),
                     preds, data, k=config.K)


MODELS = {
    "popularity": run_popularity,
    "itemknn": run_itemknn,
    "content": run_content,
    "bpr": run_bpr,
    "lightgcn": run_lightgcn,
    "sasrec": run_sasrec,
}


def main():
    parser = argparse.ArgumentParser(
        description="Run a recommender model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Available models: " + ", ".join(MODELS.keys())
    )
    parser.add_argument(
        "--model",
        type=str,
        default="bpr",
        choices=list(MODELS.keys()),
        help="Model to train and evaluate (default: bpr)"
    )
    args = parser.parse_args()

    config.set_seed()
    data = prepare_data()
    data.describe()

    model_fn = MODELS[args.model]
    model_fn(data)


if __name__ == "__main__":
    main()

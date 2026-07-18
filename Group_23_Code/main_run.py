"""Reciprocal Rank Fusion blend of BPR and SASRec candidate generators.

1: Train each model on the temporal dev split, tune RRF weights on its val Recall@10.
2: Retrain each model on full train, fuse with the tuned weights, gauge on test, write submission file.
"""
import os

from pipeline import config
from pipeline.blend import fuse, tune_weights
from pipeline.data import prepare_data, time_split
from pipeline.evaluation import report
from pipeline.models.bpr import BPR
from pipeline.models.sasrec import SASRec
from pipeline.submission import write_submission

MODELS = ["bpr", "sasrec"]
BPR_EPOCHS = 61
SASREC_EPOCHS = 3   # Because SASRec peaks at epoch 2-3 on the temporal val, then overfits


def build_preds(train_data, predict_users, n=100):
    models = {
        "bpr": BPR(dim=64, epochs=BPR_EPOCHS, lr=0.01, reg=1e-5, verbose=False).fit(train_data),
        "sasrec": SASRec(epochs=SASREC_EPOCHS, dim=64, n_blocks=2, n_heads=2, dropout=0.2,
                         max_len=50, lr=1e-3, reg=1e-5, batch_size=512, verbose=False).fit(train_data),
    }
    return {name: m.recommend(list(predict_users), n=n) for name, m in models.items()}


def main():
    config.set_seed()
    data = prepare_data()
    data.describe()

    # tuning RRF weights on the temporal val split.
    print("\n[phase 1] train on time-split dev, tune RRF weights on val")
    dev = time_split(data, q=0.9)
    preds_dev = build_preds(dev, dev.eval_all.keys(), n=100)
    weights, best_val = tune_weights(preds_dev, dev.eval_all, MODELS)
    print(f"[phase 1] tuned weights={weights}  val_recall@10={best_val:.4f}")

    # retrain on full train, fuse, gauge on test, submit.
    print("\n[phase 2] retrain on full train, fuse, evaluate on test")
    predict_users = set(data.eval_all) | set(data.sample_users)
    preds_full = build_preds(data, predict_users, n=100)
    fused = fuse(preds_full, weights, predict_users, topn=50)

    report(f"RRF blend {weights}", fused, data, k=config.K)
    write_submission(os.path.join(config.OUT_DIR, "submission.csv"),
                     fused, data, k=config.K)


if __name__ == "__main__":
    main()

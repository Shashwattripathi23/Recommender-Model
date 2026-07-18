"""Submission format"""
import pandas as pd

from . import config


def fill_topk(ranked_idxs, seen, popularity, k):
    out, chosen = [], set()
    for source in (ranked_idxs, popularity):           # model first, then popularity backfill
        for it in source:
            if it in seen or it in chosen:
                continue
            out.append(it)
            chosen.add(it)
            if len(out) == k:
                return out
    return out


def write_submission(path, predictions, data, k=None):
    k = k or config.K
    rows = []
    for user_id in data.sample_users:                  # preserve sample_submission order
        ranked = predictions.get(user_id, [])
        seen = data.seen.get(user_id, set())
        top = fill_topk(ranked, seen, data.popularity, k)
        items = ",".join(str(data.idx2item[i]) for i in top)
        rows.append({"ID": user_id, "user_id": user_id, "item_id": items})

    df = pd.DataFrame(rows, columns=["ID", "user_id", "item_id"])
    df.to_csv(path, index=False)
    print(f"Wrote {len(df)} rows -> {path}")
    return df

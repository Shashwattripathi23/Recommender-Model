"""Item-based collaborative filtering."""
import numpy as np
import scipy.sparse as sp


class ItemKNN:
    def __init__(self, topk=200, shrink=100.0):
        self.topk = topk            # neighbours kept per item
        self.shrink = shrink        # cosine shrinkage

    def fit(self, data):
        self.data = data
        rows, cols = [], []
        for user_id, seq in data.sequences.items():
            uidx = data.user2idx[user_id]
            rows.extend([uidx] * len(seq))
            cols.extend(seq)
        R = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(data.n_users, data.n_items),
        )
        self.R = R

        # Co-occurrence counts C[i,j] is number of users who interacted with both i and j
        C = (R.T @ R).tocoo()
        freq = np.asarray(R.sum(axis=0)).ravel()             # item frequency
        norm = np.sqrt(freq)
        # Cosine with shrinkage, drop the diagonal (self-similarity).
        sim = C.data / (norm[C.row] * norm[C.col] + self.shrink)
        off_diag = C.row != C.col
        S = sp.csr_matrix(
            (sim[off_diag], (C.row[off_diag], C.col[off_diag])),
            shape=(data.n_items, data.n_items),
        )
        self.S = self._truncate_topk_rows(S, self.topk)
        return self

    @staticmethod
    def _truncate_topk_rows(S, k):
        """Keep only the k largest entries in each row."""
        S = S.tocsr()
        data, indices, indptr = S.data, S.indices, S.indptr
        keep_data, keep_idx, new_indptr = [], [], [0]
        for r in range(S.shape[0]):
            lo, hi = indptr[r], indptr[r + 1]
            d, idx = data[lo:hi], indices[lo:hi]
            if len(d) > k:
                sel = np.argpartition(d, -k)[-k:]
                d, idx = d[sel], idx[sel]
            keep_data.append(d)
            keep_idx.append(idx)
            new_indptr.append(new_indptr[-1] + len(d))
        return sp.csr_matrix(
            (np.concatenate(keep_data) if keep_data else np.array([], dtype=S.dtype),
             np.concatenate(keep_idx) if keep_idx else np.array([], dtype=np.int32),
             np.array(new_indptr)),
            shape=S.shape,
        )

    def recommend(self, users, n=50, batch_size=1024):
        """user_id -> top-n item indices (train-seen removed), best first."""
        users = list(users)
        preds = {}
        for b in range(0, len(users), batch_size):
            batch = users[b:b + batch_size]
            uidx = [self.data.user2idx[u] for u in batch]
            scores = (self.R[uidx] @ self.S).toarray()        # (B, n_items)
            for row, user_id in zip(scores, batch):
                seen = self.data.seen.get(user_id)
                if seen:
                    row[list(seen)] = -np.inf
                top = np.argpartition(row, -n)[-n:]
                top = top[np.argsort(-row[top])]
                preds[user_id] = top.tolist()
        return preds

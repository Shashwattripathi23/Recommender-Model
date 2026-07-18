"""Content-based recommender.
"""
import numpy as np
import torch


class ContentRec:
    """Scores items by cosine similarity between a user's history-content centroid (mean
of the Sentence-T5 embeddings of the items they interacted with) and every item's
content embedding.
Items without metadata have a zero embedding, collaborative models compensate for them.
"""
    def __init__(self, embeddings, device=None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        E = torch.tensor(np.asarray(embeddings), dtype=torch.float32, device=self.device)
        self.E = torch.nn.functional.normalize(E, dim=1)

    def fit(self, data):
        self.data = data
        return self

    @torch.no_grad()
    def recommend(self, users, n=50, batch_size=1024):
        users = list(users)
        preds = {}
        for b in range(0, len(users), batch_size):
            batch = users[b:b + batch_size]
            centroids = []
            for user_id in batch:
                hist = self.data.sequences.get(user_id, [])
                if hist:
                    centroids.append(self.E[hist].mean(0))
                else:
                    centroids.append(torch.zeros(self.E.size(1), device=self.device))
            C = torch.nn.functional.normalize(torch.stack(centroids), dim=1)
            scores = C @ self.E.t()                                  # (B, n_items)
            for row, user_id in zip(scores, batch):
                seen = self.data.seen.get(user_id)
                if seen:
                    row[list(seen)] = float("-inf")
                preds[user_id] = torch.topk(row, n).indices.cpu().tolist()
        return preds

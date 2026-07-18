"""Recommender based on popularity."""


class PopularityRec:
    def fit(self, data):
        self.data = data
        return self

    def recommend(self, users, n=50):
        preds = {}
        for user_id in users:
            seen = self.data.seen.get(user_id, set())
            out = []
            for it in self.data.popularity:
                if it not in seen:
                    out.append(it)
                    if len(out) == n:
                        break
            preds[user_id] = out
        return preds

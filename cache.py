import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class SemanticCache:
    """
    A lightweight semantic cache.

    Instead of matching exact queries,
    we compare embeddings using cosine similarity.
    """

    def __init__(self, threshold=0.85):

        # similarity threshold determines
        # how strict cache matching should be
        self.threshold = threshold

        self.entries = []

        self.hit_count = 0
        self.miss_count = 0

    def lookup(self, query_embedding):

        best_match = None
        best_score = 0

        for entry in self.entries:

            score = cosine_similarity(
                [query_embedding],
                [entry["embedding"]]
            )[0][0]

            if score > best_score:
                best_score = score
                best_match = entry

        if best_score >= self.threshold:
            self.hit_count += 1
            return best_match, best_score

        self.miss_count += 1
        return None, best_score

    def store(self, query, embedding, result, cluster):

        self.entries.append({
            "query": query,
            "embedding": embedding,
            "result": result,
            "cluster": cluster
        })

    def stats(self):

        total = len(self.entries)

        return {
            "total_entries": total,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": self.hit_count / max(1, (self.hit_count + self.miss_count))
        }

    def clear(self):
        self.entries = []
        self.hit_count = 0
        self.miss_count = 0
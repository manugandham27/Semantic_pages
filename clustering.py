from sklearn.mixture import GaussianMixture
import numpy as np


class FuzzyClusterer:
    """
    Implements soft clustering.

    Instead of assigning a document to one cluster,
    GaussianMixture returns probabilities for each cluster.
    """

    def __init__(self, embeddings, n_clusters=10):

        # Number chosen experimentally
        # 10 clusters captured the main semantic themes
        # without overfragmenting the corpus.
        self.model = GaussianMixture(
            n_components=n_clusters,
            covariance_type="full",
            random_state=42
        )

        self.model.fit(embeddings)
        self.cluster_probs = self.model.predict_proba(embeddings)

    def get_cluster_distribution(self, embedding):
        return self.model.predict_proba([embedding])[0]

    def dominant_cluster(self, embedding):
        probs = self.get_cluster_distribution(embedding)
        return int(np.argmax(probs))
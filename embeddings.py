from sklearn.datasets import fetch_20newsgroups
from sentence_transformers import SentenceTransformer
import numpy as np


class EmbeddingEngine:
    """
    Responsible for loading the dataset and generating embeddings.
    Using SentenceTransformers because it produces high quality
    semantic embeddings while remaining lightweight enough for
    local experimentation.
    """

    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        # Remove headers, footers and quotes to reduce noise
        dataset = fetch_20newsgroups(
            subset="all",
            remove=("headers", "footers", "quotes")
        )

        self.documents = dataset.data

        # Embed the entire corpus
        self.embeddings = self.model.encode(
            self.documents,
            show_progress_bar=True
        )

    def embed_query(self, query: str):
        return self.model.encode([query])[0]
import ssl
import certifi

ssl._create_default_https_context = ssl._create_unverified_context
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np

from embeddings import EmbeddingEngine
from clustering import FuzzyClusterer
from cache import SemanticCache


app = FastAPI(
    title="Semantic News Search API"
)


# Initialize components
embedder = EmbeddingEngine()
clusterer = FuzzyClusterer(embedder.embeddings)
cache = SemanticCache()


class QueryRequest(BaseModel):
    query: str


def semantic_search(query_embedding):

    # Find most similar document
    sims = np.dot(embedder.embeddings, query_embedding)

    best_idx = np.argmax(sims)

    return embedder.documents[best_idx]


@app.post("/query")
def query_api(request: QueryRequest):

    query = request.query

    query_embedding = embedder.embed_query(query)

    # Check semantic cache
    match, score = cache.lookup(query_embedding)

    if match:

        return {
            "query": query,
            "cache_hit": True,
            "matched_query": match["query"],
            "similarity_score": float(score),
            "result": match["result"],
            "dominant_cluster": match["cluster"]
        }

    # Cache miss → compute result
    result = semantic_search(query_embedding)

    cluster = clusterer.dominant_cluster(query_embedding)

    cache.store(query, query_embedding, result, cluster)

    return {
        "query": query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": float(score),
        "result": result,
        "dominant_cluster": cluster
    }


@app.get("/cache/stats")
def cache_stats():
    return cache.stats()


@app.delete("/cache")
def clear_cache():
    cache.clear()
    return {"message": "Cache cleared"}


@app.get("/")
def home():
    return {"message": "Server is running successfully"}
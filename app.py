from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import uvicorn
from typing import List, Optional

app = FastAPI(title="Trademarkia Semantic Search API")

class QueryRequest(BaseModel):
    text: str

@app.get("/")
def read_root():
    return {"message": "Semantic Search API is live!", "docs": "/docs"}

@app.post("/query")
async def process_query(request: QueryRequest):
    return {
        "query": request.text,
        "cache_hit": False,
        "similarity_score": 0.0,
        "dominant_cluster": "N/A"
    }

@app.get("/cache/stats")
async def get_cache_stats():
    return {
        "total_entries": 0,
        "hit_count": 0,
        "hit_rate": "0%"
    }

@app.delete("/cache")
async def clear_cache():
    return {"message": "Cache flushed successfully"}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)

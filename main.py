# -----------------------------
# Imports
# -----------------------------
import os
import numpy as np
import faiss
import skfuzzy as fuzz
from fastapi import FastAPI
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from pydantic import BaseModel


# -----------------------------
# Part 1 - Load dataset
# -----------------------------
documents = []
dataset_path = "20_newsgroups"

for category in os.listdir(dataset_path):
    category_path = os.path.join(dataset_path, category)

    if os.path.isdir(category_path):
        for file in os.listdir(category_path):
            with open(os.path.join(category_path, file), "r", errors="ignore") as f:
                documents.append(f.read())


# -----------------------------
# Part 1 - Create embeddings
# -----------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(documents)
embeddings = np.array(embeddings).astype("float32")


# -----------------------------
# Part 1 - Vector database
# -----------------------------
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)


# -----------------------------
# Part 2 - Fuzzy clustering
# -----------------------------
data = embeddings.T

centers, membership, _, _, _, _, _ = fuzz.cluster.cmeans(
    data, c=12, m=2, error=0.005, maxiter=1000
)

membership = membership.T


# -----------------------------
# Part 3 - Semantic cache
# -----------------------------
cache = []
SIM_THRESHOLD = 0.85


# -----------------------------
# Part 4 - FastAPI service
# -----------------------------
app = FastAPI()

hit_count = 0
miss_count = 0


class QueryRequest(BaseModel):
    query: str


@app.post("/query")
def query_api(request: QueryRequest):
    global hit_count, miss_count

    query = request.query
    query_embedding = model.encode([query])

    # check cache
    for entry in cache:
        sim = cosine_similarity(query_embedding, entry["embedding"])[0][0]

        if sim > SIM_THRESHOLD:
            hit_count += 1

            return {
                "query": query,
                "cache_hit": True,
                "matched_query": entry["query"],
                "similarity_score": float(sim),
                "result": entry["result"],
                "dominant_cluster": entry["cluster"]
            }

    # cache miss
    miss_count += 1

    distances, indices = index.search(query_embedding.astype("float32"), k=1)

    result = documents[indices[0][0]]

    dominant_cluster = int(np.argmax(membership[indices[0][0]]))

    cache.append({
        "query": query,
        "embedding": query_embedding,
        "result": result,
        "cluster": dominant_cluster
    })

    return {
        "query": query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": result,
        "dominant_cluster": dominant_cluster
    }


@app.get("/cache/stats")
def cache_stats():
    total = hit_count + miss_count

    return {
        "total_entries": len(cache),
        "hit_count": hit_count,
        "miss_count": miss_count,
        "hit_rate": hit_count / total if total > 0 else 0
    }


@app.delete("/cache")
def clear_cache():
    global cache, hit_count, miss_count

    cache = []
    hit_count = 0
    miss_count = 0

    return {"message": "Cache cleared"}
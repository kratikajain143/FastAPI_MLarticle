# Part 1: Embedding + Vector Database Setup

import os
import re
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
import skfuzzy as fuzz
from sklearn.metrics.pairwise import cosine_similarity

dataset_path = "20_newsgroups"   # folder obtained after extracting the dataset

documents = []
metadata = []

# Load dataset
for category in os.listdir(dataset_path):
    category_path = os.path.join(dataset_path, category)

    if os.path.isdir(category_path):
        for file in os.listdir(category_path):
            file_path = os.path.join(category_path, file)

            with open(file_path, "r", errors="ignore") as f:
                text = f.read()

                # Dataset contains noisy email headers (From, Subject, Organization etc.)
                # These fields do not help semantic meaning, so we remove them.
                text = re.sub(r"From:.*\n|Subject:.*\n|Organization:.*\n", "", text)

                # Remove excessive whitespace to normalize the text
                text = re.sub(r"\s+", " ", text).strip()

                documents.append(text)
                metadata.append(category)   # store category for filtered retrieval later


# Load embedding model
# all-MiniLM-L6-v2 chosen because it is lightweight, fast, and good for semantic search tasks
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert documents into embeddings (vector representations)
embeddings = model.encode(documents)

# Convert embeddings to numpy array for FAISS
embeddings = np.array(embeddings).astype("float32")

# Initialize FAISS index
# FAISS is used because it provides fast similarity search for medium-sized datasets locally
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)

# Store embeddings in the vector database
index.add(embeddings)

print("Total documents indexed:", index.ntotal)






# Part 2: Fuzzy Clustering of document embeddings
# embeddings from Part 1 (shape: number_of_docs × embedding_dimension)
# Hard clustering forces each document into one topic.
# Since many documents in the dataset discuss overlapping topics,
# fuzzy clustering allows a document to belong to multiple clusters
# with different degrees of membership.

data = np.array(embeddings).T  
# Fuzzy C-means expects data in shape (features × samples), so we transpose

# Number of clusters (chosen experimentally; fewer than 20 because topics overlap)
# Number of clusters set to 12 instead of 20 because semantic topics
# overlap and embeddings tend to form broader topic groups.
# This value can be adjusted based on cluster inspection.
n_clusters = 12

# Run Fuzzy C-Means clustering
# m controls fuzziness (2 is standard)
centers, membership, _, _, _, _, _ = fuzz.cluster.cmeans(
    data,
    c=n_clusters,
    m=2,
    error=0.005,
    maxiter=1000
)

# membership matrix shape: (clusters × documents)
# Convert it so each row corresponds to a document
membership = membership.T

print("Number of documents:", membership.shape[0])
print("Clusters per document:", membership.shape[1])


# Show cluster membership distribution for first 5 documents
for i in range(5):
    print(f"\nDocument {i} cluster distribution:")
    
    for j, prob in enumerate(membership[i]):
        if prob > 0.05:  # show only meaningful memberships
            print(f"Cluster {j}: {prob:.2f}")





#part 3
# Cache structure: stores query, embedding, result, and cluster info
semantic_cache = []

# Tunable similarity threshold (important design parameter)
SIMILARITY_THRESHOLD = 0.85


def semantic_search(query, model, index, documents):
    # Step 1: Convert query into embedding
    query_embedding = model.encode([query]).astype("float32")

    # Step 2: Check cache for similar queries
    for entry in semantic_cache:
        cached_embedding = entry["embedding"]

        similarity = cosine_similarity(query_embedding, cached_embedding)[0][0]

        if similarity > SIMILARITY_THRESHOLD:
            print("Cache hit! Returning cached result.")
            return entry["result"]

    # Step 3: If no cache hit → perform vector search
    distances, indices = index.search(query_embedding, k=5)

    results = [documents[i] for i in indices[0]]

    # Step 4: Store new query in cache
    cache_entry = {
        "query": query,
        "embedding": query_embedding,
        "result": results
    }

    semantic_cache.append(cache_entry)

    print("Cache miss. Computed result stored in cache.")

    return results




# Part 4:
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI()

# semantic cache
cache = []

hit_count = 0
miss_count = 0

SIM_THRESHOLD = 0.85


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
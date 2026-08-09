import json
import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = "chunks.json"
EMBEDDINGS_FILE = "embeddings.npy"

print("Loading data...")
with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
    chunks = json.load(f)
embeddings = np.load(EMBEDDINGS_FILE)

print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

def cosine_similarity(query_vec, all_vecs):
    query_norm = query_vec / np.linalg.norm(query_vec)
    all_norm = all_vecs / np.linalg.norm(all_vecs, axis=1, keepdims=True)
    return all_norm @ query_norm

def search(query, top_k=3):
    query_vec = model.encode([query], convert_to_numpy=True)[0]
    scores = cosine_similarity(query_vec, embeddings)
    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in top_indices:
        results.append({
            "score": float(scores[idx]),
            "source": chunks[idx]["source"],
            "text": chunks[idx]["text"]
        })
    return results

if __name__ == "__main__":
    print("\nType a question (or 'quit' to exit):\n")
    while True:
        query = input("> ")
        if query.strip().lower() in ("quit", "exit"):
            break
        results = search(query, top_k=3)
        print()
        for i, r in enumerate(results, 1):
            print(f"[{i}] score={r['score']:.3f} | {r['source']}")
            print(f"    {r['text'][:200]}...")
            print()

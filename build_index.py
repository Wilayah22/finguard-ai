import json
import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = "chunks.json"
EMBEDDINGS_FILE = "embeddings.npy"

def main():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    texts = [c["text"] for c in chunks]

    print("Loading embedding model (first run downloads it, ~80MB)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print(f"Encoding {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    np.save(EMBEDDINGS_FILE, embeddings)
    print(f"\nDone! Embeddings shape: {embeddings.shape}")
    print(f"Saved to {EMBEDDINGS_FILE}")

if __name__ == "__main__":
    main()

from pathlib import Path
import json
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def load_index(artifacts_dir: str | Path = "artifacts"):
    artifacts_dir = Path(artifacts_dir)
    embeddings = np.load(artifacts_dir / "embeddings.npy")
    with open(artifacts_dir / "chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)

    meta_path = artifacts_dir / "chunks_meta.json"
    meta = None
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)

    # Q5: return 2 values or 3? Pick one and update ask() to match.
    return chunks, embeddings, meta
def retrieve_top_k_ids(query_embedding, chunk_embeddings, k: int = 5) -> list[int]:
    query_norm = query_embedding / np.linalg.norm(query_embedding)
    chunk_norms = chunk_embeddings / np.linalg.norm(
        chunk_embeddings, axis=1, keepdims=True
    )
    similarities = chunk_norms @ query_norm
    top_k_indices = np.argsort(similarities)[::-1][:k]
    return top_k_indices.tolist()
def retrieve_top_k(query_embedding: np.ndarray,
                   chunk_embeddings: np.ndarray,
                   chunks: list[str],
                   k: int = 5) -> list[str]:
    query_norm = query_embedding / np.linalg.norm(query_embedding)                     # Q1
    chunk_norms = chunk_embeddings / np.linalg.norm( chunk_embeddings, axis=1, keepdims=True )
    similarities = chunk_norms @ query_norm                     # Q3: what is @ doing?
    top_k_indices = np.argsort(similarities)[::-1][:k]
    return [chunks[i] for i in top_k_indices]

if __name__ == "__main__":
    chunks, embeddings = load_index()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    query = "Our launch failed and the team wants to rebuild everything from scratch."
    query_vec = model.encode(query)
    results = retrieve_top_k(query_vec, embeddings, chunks, k=3)
    for i, chunk in enumerate(results, start=1):
        print(f"\n--- result {i} ---")
        print(chunk[:200])
    
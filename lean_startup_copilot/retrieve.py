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
def _cosine_sims(query_embedding, chunk_embeddings) -> np.ndarray:
    query_norm = query_embedding / np.linalg.norm(query_embedding)
    chunk_norms = chunk_embeddings / np.linalg.norm(
        chunk_embeddings, axis=1, keepdims=True
    )
    return chunk_norms @ query_norm


def retrieve_top_k_ids(query_embedding, chunk_embeddings, k: int = 5) -> list[int]:
    similarities = _cosine_sims(query_embedding, chunk_embeddings)
    top_k_indices = np.argsort(similarities)[::-1][:k]
    return top_k_indices.tolist()


def cosine_scores_for_ids(
    query_embedding,
    chunk_embeddings,
    ids: list[int],
) -> list[tuple[int, float]]:
    """Dense cosine for each id (same geometry as Phase 1 retrieve)."""
    similarities = _cosine_sims(query_embedding, chunk_embeddings)
    return [(i, float(similarities[i])) for i in ids]


def print_cosine_margin(
    query_embedding,
    chunk_embeddings,
    ids: list[int],
    meta: list[dict] | None = None,
    label: str = "dense cosine",
    close_gap: float = 0.05,
) -> None:
    """
    Print cosine per id + gap between #1 and #2.
    Small gap => ranking is ambiguous => rerank more likely to help.
    """
    scored = cosine_scores_for_ids(query_embedding, chunk_embeddings, ids)
    # show in the order given (fused/shortlist order), also note best-by-cosine
    print(f"{label} (shortlist order):")
    for rank, (cid, sim) in enumerate(scored, start=1):
        heading = ""
        if meta and 0 <= cid < len(meta):
            heading = meta[cid].get("heading") or ""
            heading = f" | {heading[:60]}"
        print(f"  {rank:2}. id={cid:4} cos={sim:.4f}{heading}")

    by_cos = sorted(scored, key=lambda x: x[1], reverse=True)
    if len(by_cos) >= 2:
        gap = by_cos[0][1] - by_cos[1][1]
        print(
            f"  margin top1-top2 (by cosine): {gap:.4f} "
            f"(id {by_cos[0][0]} vs {by_cos[1][0]})"
        )
        if gap < close_gap:
            print(
                f"  hint: close margin (<{close_gap}) -> rerank may help"
            )
        else:
            print(
                f"  hint: wide margin (>={close_gap}) -> rerank often adds little"
            )


def retrieve_top_k(query_embedding: np.ndarray,
                   chunk_embeddings: np.ndarray,
                   chunks: list[str],
                   k: int = 5) -> list[str]:
    similarities = _cosine_sims(query_embedding, chunk_embeddings)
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
    
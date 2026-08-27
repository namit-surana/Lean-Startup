

from __future__ import annotations

from sentence_transformers import CrossEncoder

# R1: local cross-encoder model id (ms-marco MiniLM is a common free choice)
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def rerank_ids(
    query: str,
    chunks: list[str],
    candidate_ids: list[int],
    top_k: int = 5,
    model_name: str = RERANK_MODEL,
) -> list[int]:
    """
    Stage 2: score each (query, chunk) pair; return best top_k ids.

    candidate_ids: shortlist from dense/BM25/hybrid (size N, e.g. 20)
    top_k: how many to keep after rerank (e.g. 5)
    """
    if not candidate_ids:
        return []

    top_k = min(top_k, len(candidate_ids))

    # R2: construct the CrossEncoder
    model = CrossEncoder(model_name)

    # R3: each pair is (query, chunk_text) for one candidate id
    pairs = [(query,chunks[i]) for i in candidate_ids]

    # R4: one relevance score per pair
    scores = model.predict(pairs)


    # R5: sort candidate ids by score high → low, keep top_k
    ranked = sorted(
        zip(candidate_ids, scores),
        key=lambda x: float(x[1]),
        reverse=True,  # R6: True or False for highest score first?
    )

    print(f"rerank: scored {len(candidate_ids)} candidates -> top {top_k}")
    for i, (cid, score) in enumerate(ranked[:top_k], start=1):
        print(f"  {i}. id={cid} ce={float(score):.3f}")

    # R7: return only the ids (not the scores)
    return [cid for cid, _ in ranked[:top_k]]

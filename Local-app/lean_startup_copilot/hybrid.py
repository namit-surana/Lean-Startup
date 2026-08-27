from __future__ import annotations


def rrf_fuse(
    *ranked_lists: list[int],
    k: int = 60,
    top_k: int = 5,
) -> list[int]:
    """
    ranked_lists: each is best→worst chunk ids (e.g. dense_ids, sparse_ids)
    returns top_k ids by RRF score
    """
    scores: dict[int, float] = {}

    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):  # rank starts at 1
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    # sort by score descending
    ranked_ids = sorted(scores.keys(), key=lambda i: scores[i], reverse=True)
    return ranked_ids[:top_k]


if __name__ == "__main__":
    dense = [0, 1, 2]
    sparse = [1, 0, 2]
    print(rrf_fuse(dense, sparse, top_k=3))
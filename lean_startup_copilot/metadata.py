from __future__ import annotations

from lean_startup_copilot.bm25 import tokenize  # reuse same tokenizer


def heading_match_ids(
    meta: list[dict],
    query: str,
    min_token_hits: int = 1,
) -> list[int]:
    """Return chunk ids whose heading shares tokens with the query."""
    q_tokens = set(tokenize(query))
    # Q1: drop ultra-generic tokens that match too many headings?
    # e.g. remove {"lean", "startup", "book", "chapter"} if present
    stop = {"lean", "startup", "book", "chapter", "the"}
    q_tokens -= stop

    ids = []
    for i, row in enumerate(meta):
        heading = (row.get("heading") or "").lower()
        if not heading:
            continue
        # Q2: how do you test overlap between q_tokens and heading words?
        h_tokens = set(tokenize(heading))
        if len(q_tokens & h_tokens) >= min_token_hits:
            ids.append(i)
    return ids


def apply_postfilter(
    all_ids: list[int] | None,
    meta: list[dict] | None,
    query: str,
    min_keep: int = 5,
) -> list[int] | None:
    """
    Heading-token matches for post-filtering retrieved ids.
    Returns matched chunk ids, or None meaning 'skip filter / keep retrieved set'.
    all_ids: unused today (kept for a future true pre-filter API).
    """
    if not meta:
        return None

    matched = heading_match_ids(meta, query)
    # Q3: if not enough matches, return ??? (fallback)
    if len(matched) < min_keep:
        print(f"postfilter: only {len(matched)} heading hits -> skip filter")
        return None

    print(f"postfilter: {len(matched)} chunks by heading")
    return matched

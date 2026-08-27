from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from lean_startup_copilot.bm25 import BM25Index
from lean_startup_copilot.chunking import chunk_sections
from lean_startup_copilot.embed import MODEL_NAME, embed_chunks, save_index
from lean_startup_copilot.extract import (
    extract_sections_from_epub,
    save_raw_text,
    sections_to_flat_text,
)
from lean_startup_copilot.generate import generate_answer
from lean_startup_copilot.hybrid import rrf_fuse
from lean_startup_copilot.metadata import apply_postfilter
from lean_startup_copilot.multi_query import fuse_multi_lists, generate_query_variants
from lean_startup_copilot.parent import expand_child_ids, load_parents, save_parents
from lean_startup_copilot.prompt import build_prompt
from lean_startup_copilot.retrieve import (
    load_index,
    print_cosine_margin,
    retrieve_top_k_ids,
)
from lean_startup_copilot.rerank import rerank_ids


def build_index(book_path: str | Path = "data/lean_startup.epub") -> None:
    book_path = Path(book_path)
    sections = extract_sections_from_epub(book_path)
    flat = sections_to_flat_text(sections)
    save_raw_text(flat)

    records, parents = chunk_sections(sections)
    texts = [r["text"] for r in records]
    print("sections:", len(sections), "parents:", len(parents), "children:", len(records))
    print("sample headings:", [r["heading"] for r in records[:5]])

    bm25 = BM25Index()
    bm25.build(texts)
    bm25.save("artifacts/bm25.json")
    print(f"BM25: N={bm25.N}, avgdl={bm25.avgdl:.1f}, terms={len(bm25.df)}")

    embeddings = embed_chunks(texts)
    save_index(records, embeddings)
    save_parents(parents)
    print(f"Indexed {len(texts)} children, shape={embeddings.shape}, parents={len(parents)}")


def _retrieve_one(
    query: str,
    *,
    retriever: str,
    model: SentenceTransformer,
    embeddings: np.ndarray,
    bm25: BM25Index | None,
    shortlist: int,
    channel_n: int,
) -> list[int]:
    """Dense / sparse / hybrid retrieve for a single query string."""
    if retriever == "dense":
        query_vec = model.encode(query)
        return retrieve_top_k_ids(query_vec, embeddings, k=shortlist)

    if retriever == "sparse":
        assert bm25 is not None
        return bm25.search(query, k=shortlist)

    # hybrid
    assert bm25 is not None
    query_vec = model.encode(query)
    dense_ids = retrieve_top_k_ids(query_vec, embeddings, k=channel_n)
    sparse_ids = bm25.search(query, k=channel_n)
    return rrf_fuse(dense_ids, sparse_ids, top_k=shortlist)


def ask(
    question: str,
    k: int = 5,
    retriever: str = "hybrid",
    expand_parent: bool = True,
    max_parents: int = 3,
    rerank: bool = False,
    rerank_n: int = 20,
    multi_query: bool = False,
    multi_n: int = 3,
) -> str:
    """Retrieve (optional multi-query), optional CE rerank, then generate."""
    retriever = retriever.lower().strip()
    if retriever not in {"dense", "sparse", "hybrid"}:
        raise ValueError("retriever must be one of: dense, sparse, hybrid")

    chunks, embeddings, meta = load_index()
    model = SentenceTransformer(MODEL_NAME)
    # Cosine debug + CE always use the *original* user question
    query_vec = model.encode(question)

    # Wider shortlist when multi-query and/or rerank (then cut to k)
    shortlist = rerank_n if (rerank or multi_query) else k
    channel_n = max(20, shortlist)

    bm25 = None
    if retriever in {"sparse", "hybrid"}:
        bm25 = BM25Index.load("artifacts/bm25.json")

    if multi_query:
        variants = generate_query_variants(question, n=multi_n)
        ranked_lists: list[list[int]] = []
        for i, q in enumerate(variants, start=1):
            one = _retrieve_one(
                q,
                retriever=retriever,
                model=model,
                embeddings=embeddings,
                bm25=bm25,
                shortlist=shortlist,
                channel_n=channel_n,
            )
            print(f"multi-query retrieve[{i}/{len(variants)}] top: {one[:5]}")
            ranked_lists.append(one)
        ids = fuse_multi_lists(ranked_lists, top_k=shortlist)
        print(f"multi-query fused ids ({len(ids)}): {ids}")
    else:
        ids = _retrieve_one(
            question,
            retriever=retriever,
            model=model,
            embeddings=embeddings,
            bm25=bm25,
            shortlist=shortlist,
            channel_n=channel_n,
        )
        print(f"retriever={retriever} ids: {ids}")

    print_cosine_margin(
        query_vec, embeddings, ids, meta=meta, label="before rerank | dense cosine"
    )

    if rerank:
        ids = rerank_ids(question, chunks, ids, top_k=k)
        print_cosine_margin(
            query_vec,
            embeddings,
            ids,
            meta=meta,
            label="after rerank | dense cosine (CE order)",
        )
    elif len(ids) > k:
        ids = ids[:k]
        print(f"truncated to k={k} (no rerank): {ids}")

    allowed = apply_postfilter(None, meta, question, min_keep=3)
    if allowed is not None:
        allowed_set = set(allowed)
        filtered = [i for i in ids if i in allowed_set]
        if len(filtered) >= min(k, 3):
            ids = filtered[:k]
            print("postfilter: applied to fused/top ids ->", ids)
        else:
            print("postfilter: intersection too small -> keep unfiltered ids")

    if meta:
        print("child headings:", [meta[i].get("heading") for i in ids])

    if expand_parent:
        parents = load_parents()
        retrieved = expand_child_ids(ids, meta, parents, max_parents=max_parents)
        if retrieved:
            print(f"expand=parent count={len(retrieved)} (max={max_parents})")
        else:
            print("expand=parent skipped (missing parents/meta) -> child text")
            retrieved = None
    else:
        retrieved = None

    if not retrieved:
        def format_chunk(i: int) -> str:
            body = chunks[i]
            if not meta:
                return body
            heading = meta[i].get("heading")
            return f"[{heading}]\n{body}" if heading else body

        retrieved = [format_chunk(i) for i in ids]

    prompt = build_prompt(question, retrieved)
    return generate_answer(prompt)

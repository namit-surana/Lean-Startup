from pathlib import Path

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
from lean_startup_copilot.parent import expand_child_ids, load_parents, save_parents
from lean_startup_copilot.prompt import build_prompt
from lean_startup_copilot.retrieve import load_index, retrieve_top_k_ids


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


def ask(
    question: str,
    k: int = 5,
    retriever: str = "hybrid",
    expand_parent: bool = True,
    max_parents: int = 3,
) -> str:
    """Retrieve with dense, sparse, or hybrid (RRF), then generate."""
    retriever = retriever.lower().strip()
    if retriever not in {"dense", "sparse", "hybrid"}:
        raise ValueError("retriever must be one of: dense, sparse, hybrid")

    chunks, embeddings, meta = load_index()
    n = max(20, k)
    ids: list[int]

    if retriever == "dense":
        model = SentenceTransformer(MODEL_NAME)
        query_vec = model.encode(question)
        ids = retrieve_top_k_ids(query_vec, embeddings, k=k)
        print(f"retriever=dense ids: {ids}")

    elif retriever == "sparse":
        bm25 = BM25Index.load("artifacts/bm25.json")
        ids = bm25.search(question, k=k)
        print(f"retriever=sparse ids: {ids}")

    else:  # hybrid
        bm25 = BM25Index.load("artifacts/bm25.json")
        model = SentenceTransformer(MODEL_NAME)
        query_vec = model.encode(question)
        dense_ids = retrieve_top_k_ids(query_vec, embeddings, k=n)
        sparse_ids = bm25.search(question, k=n)
        ids = rrf_fuse(dense_ids, sparse_ids, top_k=k)
        print("retriever=hybrid")
        print(f"  dense ids:  {dense_ids[:10]}")
        print(f"  sparse ids: {sparse_ids[:10]}")
        print(f"  fused ids:  {ids}")

    # Task 7 (partial): heading post-filter with fallback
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

    # Task 8: search children, expand unique parents into the prompt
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

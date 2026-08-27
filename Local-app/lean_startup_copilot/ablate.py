"""Ablation: compare dense / sparse / hybrid retrieval ids (and optional LLM)."""

from __future__ import annotations

import argparse
from pathlib import Path

from sentence_transformers import SentenceTransformer

from lean_startup_copilot.bm25 import BM25Index
from lean_startup_copilot.embed import MODEL_NAME
from lean_startup_copilot.generate import generate_answer
from lean_startup_copilot.hybrid import rrf_fuse
from lean_startup_copilot.prompt import build_prompt
from lean_startup_copilot.retrieve import load_index, retrieve_top_k_ids

SCENARIO_DIR = Path("data/scenarios")


def retrieve_ids(question: str, k: int = 5) -> dict[str, list[int]]:
    chunks, embeddings = load_index()
    bm25 = BM25Index.load("artifacts/bm25.json")
    model = SentenceTransformer(MODEL_NAME)
    query_vec = model.encode(question)
    n = max(20, k)

    dense_ids = retrieve_top_k_ids(query_vec, embeddings, k=n)
    sparse_ids = bm25.search(question, k=n)
    fused_ids = rrf_fuse(dense_ids, sparse_ids, top_k=k)

    return {
        "dense": dense_ids[:k],
        "sparse": sparse_ids[:k],
        "hybrid": fused_ids,
        "_chunks": chunks,  # type: ignore[dict-item]
        "_dense_pool": dense_ids,
        "_sparse_pool": sparse_ids,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Also call Ollama for each mode (slow)",
    )
    parser.add_argument(
        "--scenario",
        type=Path,
        action="append",
        help="Specific scenario file(s); default = all in data/scenarios",
    )
    args = parser.parse_args()

    files = args.scenario or sorted(SCENARIO_DIR.glob("*.txt"))
    for path in files:
        question = path.read_text(encoding="utf-8")
        print("\n" + "=" * 72)
        print(f"SCENARIO: {path.name}")
        print("=" * 72)
        result = retrieve_ids(question, k=args.k)
        chunks = result.pop("_chunks")  # type: ignore[misc]
        result.pop("_dense_pool", None)
        result.pop("_sparse_pool", None)

        for mode, ids in result.items():
            print(f"{mode:7} ids: {ids}")
            if args.generate:
                retrieved = [chunks[i] for i in ids]
                answer = generate_answer(build_prompt(question, retrieved))
                print(f"{mode} answer:\n{answer}\n")


if __name__ == "__main__":
    main()

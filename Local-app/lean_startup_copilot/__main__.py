import argparse
from pathlib import Path

from lean_startup_copilot.pipeline import ask, build_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Lean Startup Copilot (book RAG)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("index", help="Extract, chunk, embed, build BM25, save artifacts")

    ask_p = sub.add_parser("ask", help="Ask a scenario against the book index")
    ask_p.add_argument("--scenario", type=Path, required=True)
    ask_p.add_argument("--k", type=int, default=5)
    ask_p.add_argument(
        "--retriever",
        choices=["dense", "sparse", "hybrid"],
        default="hybrid",
        help="Retrieval mode for ablation (default: hybrid)",
    )
    ask_p.add_argument(
        "--rerank",
        action="store_true",
        help="Phase 4: cross-encoder rerank shortlist before parent expand",
    )
    ask_p.add_argument(
        "--rerank-n",
        type=int,
        default=20,
        help="Candidates before cross-encoder / multi-query fuse size (default: 20)",
    )
    ask_p.add_argument(
        "--multi-query",
        action="store_true",
        help="Phase 4: LLM rewrites + retrieve each + RRF fuse",
    )
    ask_p.add_argument(
        "--multi-n",
        type=int,
        default=3,
        help="Number of LLM rewrites (original always included)",
    )

    args = parser.parse_args()

    if args.command == "index":
        build_index()
    elif args.command == "ask":
        question = args.scenario.read_text(encoding="utf-8")
        print(
            ask(
                question,
                k=args.k,
                retriever=args.retriever,
                rerank=args.rerank,
                rerank_n=args.rerank_n,
                multi_query=args.multi_query,
                multi_n=args.multi_n,
            )
        )


if __name__ == "__main__":
    main()

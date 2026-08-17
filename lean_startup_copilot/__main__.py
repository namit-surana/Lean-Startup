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

    args = parser.parse_args()

    if args.command == "index":
        build_index()
    elif args.command == "ask":
        question = args.scenario.read_text(encoding="utf-8")
        print(ask(question, k=args.k, retriever=args.retriever))


if __name__ == "__main__":
    main()

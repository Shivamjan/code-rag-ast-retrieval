"""
Interactive CLI for querying an indexed codebase

Usage:
    python scripts/query_cli.py --collection my_project
    python scripts/query_cli.py --collection my_project --strategy dense --no-rerank
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.pipeline import CodeRAGPipeline

BANNER = """
            ╔═══════════════════════════════════════╗
            ║         CodeRAG — Code Assistant      ║
            ╚═══════════════════════════════════════╝
            Type your question, or:
            :sources   — show sources for last answer
            :strategy  — change retrieval strategy
            :quit      — exit
            """

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", required=True)
    parser.add_argument("--strategy", default="hybrid", choices=["dense", "bm25", "hybrid"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()

    print(BANNER)
    print(f"Collection: {args.collection}")
    print(f"Strategy:   {args.strategy}")
    print(f"Reranking:  {'off' if args.no_rerank else 'on'}")
    print()

    pipeline = CodeRAGPipeline(args.collection)
    if not pipeline.load_bm25() and args.strategy in ("bm25", "hybrid"):
        print("Falling back to dense retrieval.")
        print("Run: python scripts/index_repo.py --path <repo> --collection", args.collection)
        print()

    current_strategy = args.strategy
    last_result = None

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodBye!")
            break

        if not question:
            continue

        if question == ":quit":
            print("GoodBye!")
            break
        elif question == ":sources":
            if last_result is None:
                print("No previous query!\n")
            else:
                print("\nSources:")
                for i, s in enumerate(last_result.sources, 1):
                    print(f"  {i}. {s.get('filepath', '?')}:{s.get('start_line', '?')} "
                          f"[{s.get('chunk_type', '')}] {s.get('name', '')}")
                print()
            continue
        elif question == ":strategy":
            opts = ["dense", "bm25", "hybrid"]
            print(f"Current: {current_strategy}. Options: {opts}")
            choice = input("New strategy: ").strip()
            if choice in opts:
                current_strategy = choice
                print(f"Switched to: {current_strategy}\n")
            else:
                print("No change.\n")
            continue

        print("\nThinkinng...", end="\r")
        try:
            result = pipeline.query(question=question,
                                        top_k=args.top_k,
                                        strategy=current_strategy,
                                        rerank=not args.no_rerank,
                                    )
            last_result = result
            print(f"\nAssistant_:\n{result.answer}\n")
            print(f"  (retrieved {len(result.retrieved_chunks)} chunks "
                  f"via {result.strategy})\n")
        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()

"""
Index a local Python repository from the command line.

Usage:
    python scripts/index_repo.py --path /path/to/repo --collection my_project
    python scripts/index_repo.py --path . --collection myproject --overwrite
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import CodeRAGPipeline


def main():
    parser = argparse.ArgumentParser(description="Index a Python codebase for RAG")
    parser.add_argument("--path", required=True, help="Path to the repo")
    parser.add_argument("--collection", required=True, help="Collection name")
    parser.add_argument("--overwrite", action="store_true", help="Re-index from scratch")
    args = parser.parse_args()

    repo = Path(args.path).resolve()
    if not repo.exists():
        print(f"Error: path does not exist: {repo}")
        sys.exit(1)

    print(f"\nIndexing: {repo}")
    print(f"Collection: {args.collection}\n")

    pipeline = CodeRAGPipeline(args.collection)
    t0 = time.time()
    n = pipeline.index(str(repo), overwrite=args.overwrite)
    elapsed = time.time() - t0

    stats = pipeline.stats()
    print(f"\n{'='*50}")
    print(f"Done in {elapsed:.1f}s")
    print(f"Chunks indexed:  {n}")
    print(f"Total in store:  {stats['vector_store']['count']}")
    print(f"Sample names:    {stats['vector_store']['sample_names']}")
    print(f"BM25 ready:      {stats['bm25_loaded']}")
    print(f"{'='*50}\n")
    print(f"To query: python scripts/query_cli.py --collection {args.collection}")


if __name__ == "__main__":
    main()

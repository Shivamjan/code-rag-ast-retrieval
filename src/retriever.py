"""
Hybrid retrieval pipeline:
  1. Dense search  (ChromaDB cosine similarity)
  2. Sparse search (BM25)
  3. Reciprocal Rank Fusion to merge result lists
  4. Cross-encoder reranking (optional but default)

The public interface is `retrieve()`.
"""

from __future__ import annotations

import os
from typing import Literal, Optional

from dotenv import load_dotenv

from src.bm25_index import BM25Index
from src.embedder import dense_search

load_dotenv()

RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "20"))

Strategy = Literal["dense", "bm25", "hybrid"]

# Lazy-loaded cross-encode
_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


#Reciprocal Rank Fusion 
def _rrf(ranked_lists: list[list[dict]], k: int = 60) -> list[dict]:
    """
    Combine multiple ranked lists using Reciprocal Rank Fusion.
      Returns merged list sorted by fused score(desc).
    """
    scores: dict[str, float] = {}
    docs: dict[str, dict] = {}

    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            doc_id = item["id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            docs[doc_id] = item 

    merged = [
        {**docs[doc_id], "score": score}
        for doc_id, score in sorted(scores.items(), key=lambda x: -x[1])
    ]
    return merged


# Re-score candidates with a cross-encoder and return top_k. 
def _rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:

    if not candidates:
        return candidates

    try:
        reranker = _get_reranker()
        pairs = [(query, c["text"][:1024]) for c in candidates]  # truncate long chunks
        cross_scores = reranker.predict(pairs)

        for c, s in zip(candidates, cross_scores):
            c["rerank_score"] = float(s)

        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]

    except Exception as e:
        print(f"  [warn] reranker failed ({e}), using original order")
        return candidates[:top_k]



# Public API 
def retrieve(query: str,
            collection_name: str,
            bm25_index: Optional[BM25Index] = None,
            top_k: int = 5,
            strategy: Strategy = "hybrid",
            rerank: bool = True,
            verbose: bool = False,
        ) -> list[dict]:
    """
    Retrieve the most relevant code chunks for a query.

    Args:
        query:           Natural language question about the codebase.
        collection_name: Name of the ChromaDB collection to search.
        bm25_index:      Pre-built BM25Index. 'Required' if strategy != "dense".
        top_k:           Number of results to return.
        strategy:        "dense". /"bm25" /"hybrid"
        rerank:          Apply cross-encoder reranking.
        verbose:         Print intermediate retrieval steps.

    Returns:
        List of result dicts, each with keys:
          id, text, metadata (filepath, start_line, name, chunk_type), score
    """
    fetch_k = RERANK_CANDIDATES if rerank else top_k

    dense_results: list[dict] = []
    bm25_results: list[dict] = []

    #Dense
    if strategy in ("dense", "hybrid"):
        dense_results = dense_search(query, collection_name, top_k=fetch_k)
        if verbose:
            print(f"  Dense: {len(dense_results)} candidates")

    #BM25
    if strategy in ("bm25", "hybrid"):
        if bm25_index is None:
            raise ValueError("bm25_index must be provided for 'bm25' or 'hybrid' strategy")
        bm25_results = bm25_index.search(query, top_k=fetch_k)
        if verbose:
            print(f"  BM25:  {len(bm25_results)} candidates")

    #Fuse
    if strategy == "hybrid":
        candidates = _rrf([dense_results, bm25_results])
    elif strategy == "dense":
        candidates = dense_results
    else:
        candidates = bm25_results

    if verbose:
        print(f"  After fusion: {len(candidates)} candidates")

    #Rerank
    if rerank and candidates:
        results = _rerank(query, candidates[:RERANK_CANDIDATES], top_k=top_k)
    else:
        results = candidates[:top_k]

    return results


def format_context(results: list[dict]) -> str:
    parts = []
    for i, r in enumerate(results, 1):
        meta = r.get("metadata", {})
        filepath = meta.get("filepath", "unknown")
        name = meta.get("name", "")
        start_line = meta.get("start_line", "?")
        chunk_type = meta.get("chunk_type", "")
        parent = meta.get("parent_class", "")

        header_parts = [filepath, f"line {start_line}"]
        if chunk_type:
            header_parts.append(chunk_type)
        if parent:
            header_parts.append(f"class {parent}")
        if name:
            header_parts.append(f"`{name}`")

        header = " | ".join(header_parts)
        parts.append(f"[Chunk {i}: {header}]\n{r['text']}")

    return "\n\n" + ("─" * 60) + "\n\n".join(parts)

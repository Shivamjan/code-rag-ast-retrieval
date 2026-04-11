"""
Sparse BM25 retrieval layer using rank-bm25.
Persists the index to disk using pickle for fast startup.
"""

from __future__ import annotations

import os
import pickle
import re
from pathlib import Path
from typing import Optional

from rank_bm25 import BM25Okapi

from src.chunker import CodeChunk

BM25_CACHE_DIR = Path(os.getenv("CHROMA_PATH", "./chroma_db")) / "bm25_cache"


#Tokenizer
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def tokenize(text: str) -> list[str]:
    """
    Code-aware tokenizer:
    1. Split camelCase/PascalCase identifiers
    2. Split on non-alphanum characters
    3. Lowercase and filter short tokens
    """
    # expand camelCase
    text = _CAMEL_RE.sub(" ", text)
    # split on anything non-alphanumeric
    tokens = re.split(r"[^a-zA-Z0-9_]+", text)
    # lowercase, remove very short tokens and pure numbers
    return [t.lower() for t in tokens if len(t) > 1 and not t.isdigit()]


class BM25Index:
    def __init__(self, chunks: list[CodeChunk], bm25: BM25Okapi):
        self.chunks = chunks
        self._bm25 = bm25

    @classmethod
    def build(cls, chunks: list[CodeChunk]) -> "BM25Index":
        """Build a BM25 index from a list of CodeChunks."""
        corpus = [tokenize(c.text) for c in chunks]
        bm25 = BM25Okapi(corpus)
        return cls(chunks, bm25)

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        Return top_k chunks by BM25 score.
        Returns:
            List of dicts: {id, text, metadata, score}
        """
        query_tokens = tokenize(query)
        scores = self._bm25.get_scores(query_tokens)

        import numpy as np
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                break
            c = self.chunks[idx]
            results.append({
                "id": c.id,
                "text": c.text,
                "metadata": c.to_dict(),
                "score": float(scores[idx]),
            })
        return results

    def save(self, collection_name: str) -> Path:
        BM25_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = BM25_CACHE_DIR / f"{collection_name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(self, f)
        return path

    @classmethod
    def load(cls, collection_name: str) -> Optional["BM25Index"]:
        path = BM25_CACHE_DIR / f"{collection_name}.pkl"
        if not path.exists():
            return None
        with open(path, "rb") as f:
            return pickle.load(f)


def get_or_build_bm25(
                    chunks: list[CodeChunk],
                    collection_name: str,
                    force_rebuild: bool = False,
                ) -> BM25Index:
    if not chunks:
        raise ValueError("Cannot build BM25 index: no chunks provided")

    if not force_rebuild:
        cached = BM25Index.load(collection_name)
        if cached is not None:
            return cached

    idx = BM25Index.build(chunks)
    idx.save(collection_name)
    return idx

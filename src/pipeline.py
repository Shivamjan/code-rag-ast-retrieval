"""
pipeline.py
───────────
High-level orchestration: ties together chunker -> embedder -> BM25 -> retriever -> generator.

Used assingle entry point for both indexing and querying.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

from src.bm25_index import BM25Index, get_or_build_bm25
from src.chunker import CodeChunk, chunk_repo
from src.embedder import collection_stats, index_chunks
from src.generator import generate
from src.retriever import Strategy, retrieve

load_dotenv()

DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "5"))


@dataclass
class QueryResult:
    question: str
    answer: str
    sources: list[dict]
    retrieved_chunks: list[dict]
    strategy: str
    collection: str


@dataclass
class CodeRAGPipeline:
    """
    Stateful pipeline that holds references to the indexed chunks and BM25 index.

    Typical usage:
        pipeline = CodeRAGPipeline("my_collection")
        pipeline.index("/path/to/repo")
        result = pipeline.query("Where is the login logic?")
        print(result.answer)
    """

    collection_name: str
    _chunks: list[CodeChunk] = field(default_factory=list, repr=False)
    _bm25: Optional[BM25Index] = field(default=None, repr=False)

    #Indexing 
    def index(
                self,
                repo_path: str,
                overwrite: bool = False,
                verbose: bool = True,
            ) -> int:
        if verbose:
            print(f"Scanning {repo_path} ...")

        self._chunks = chunk_repo(repo_path)

        if verbose:
            print(f"  Found {len(self._chunks)} semantic chunks")

        n = index_chunks(
            self._chunks,
            collection_name=self.collection_name,
            overwrite=overwrite,
            verbose=verbose,
        )

        if verbose:
            print("Building BM25 index ...")

        self._bm25 = get_or_build_bm25(
            self._chunks,
            collection_name=self.collection_name,
            force_rebuild=overwrite,
        )

        return n

    def load_bm25(self) -> bool:
        self._bm25 = BM25Index.load(self.collection_name)
        return self._bm25 is not None





    #Querying 
    def query(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        strategy: Strategy = "hybrid",
        rerank: bool = True,
        verbose: bool = False,
    ) -> QueryResult:
        """
        Answer a question about the indexed codebase.

        Args:
            question: Natural language question.
            top_k:    Number of chunks to pass to the LLM.
            strategy: "dense" | "bm25" | "hybrid"
            rerank:   Apply cross-encoder reranking.
            verbose:  Print retrieval details.

        Returns:
            QueryResult with answer, sources, and raw chunks.
        """
        if strategy in ("bm25", "hybrid") and self._bm25 is None:
            loaded = self.load_bm25()
            if not loaded:
                if verbose:
                    print("  BM25 index not found on disk, falling back to dense")
                strategy = "dense"

        chunks = retrieve(
                        query=question,
                        collection_name=self.collection_name,
                        bm25_index=self._bm25,
                        top_k=top_k,
                        strategy=strategy,
                        rerank=rerank,
                        verbose=verbose,
                    )

        result = generate(question=question, retrieved_chunks=chunks, verbose=verbose)

        return QueryResult(
            question=question,
            answer=result["answer"],
            sources=result["sources"],
            retrieved_chunks=chunks,
            strategy=strategy,
            collection=self.collection_name,
        )

########################
    # Utilities 
    def stats(self) -> dict:
        return {
            "collection": self.collection_name,
            "vector_store": collection_stats(self.collection_name),
            "bm25_loaded": self._bm25 is not None,
            "chunks_in_memory": len(self._chunks),
        }

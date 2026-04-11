"""
Handles embedding generation and ChromaDB vector store operations.

Supported embedding backends:
  1. OpenAI (default)         — text-embedding-3-small / ada-002 / etc.
  2. BGE models (local)       — BAAI/bge-base-en-v1.5, bge-large-en-v1.5
     Requires query:/passage: prefixes — handled automatically here.
  3. Generic sentence-transformers — all-MiniLM-L6-v2, etc.
"""

from __future__ import annotations

import os
import time
from typing import Optional

import chromadb
from chromadb import EmbeddingFunction, Documents, Embeddings
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import load_dotenv

from src.chunker import CodeChunk

load_dotenv()

#Config 
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
USE_LOCAL_MODEL = os.getenv("USE_LOCAL_MODEL", "false").lower() == "true"

BATCH_SIZE = 64

# BGE model families that require query:/passage: prefixes
_BGE_PREFIXES = ("BAAI/bge", "bge-base", "bge-large", "bge-small", "bge-m3")

def _is_bge(model_name: str) -> bool:
    return any(model_name.lower().startswith(p.lower()) for p in _BGE_PREFIXES)



class BGEEmbeddingFunction(EmbeddingFunction):
    """
    Wraps sentence-transformers with mandatory query:/passage: prefixes
    required by all BAAI/bge-* models for correct asymmetric retrieval.

    Without these prefixes, BGE vectors are in the wrong subspace and
    cosine similarity between queries and documents is near-zero.
    """

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        print(f"  [embedder] Loading BGE model: {model_name}")
        self._model = SentenceTransformer(model_name)
        self._model_name = model_name

    def __call__(self, input: Documents) -> Embeddings:
        texts = []
        for text in input:
            if text.startswith("query: ") or text.startswith("passage: "):
                texts.append(text) 
            else:
                texts.append("passage: " + text)
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return vecs.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string with the correct prefix."""
        vec = self._model.encode(
            ["query: " + query], normalize_embeddings=True
        )
        return vec[0].tolist()


class GenericSentenceTransformerEF(EmbeddingFunction):
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        print(f"  [embedder] Loading model: {model_name}")
        self._model = SentenceTransformer(model_name)

    def __call__(self, input: Documents) -> Embeddings:
        vecs = self._model.encode(list(input), normalize_embeddings=True)
        return vecs.tolist()

    def embed_query(self, query: str) -> list[float]:
        vec = self._model.encode([query], normalize_embeddings=True)
        return vec[0].tolist()

###########################################

#Embedding function factory 

# Module-level cache so the model is only loaded once per process
_ef_cache: dict[str, EmbeddingFunction] = {}


def get_embedding_function() -> EmbeddingFunction:
    """
    Return the configured embedding function.

    Selection logic:
      USE_LOCAL_MODEL=false  → OpenAI (EMBEDDING_MODEL env var)
      USE_LOCAL_MODEL=true   → BGE-aware or generic sentence-transformers
                               (LOCAL_EMBEDDING_MODEL env var, default: bge-base-en-v1.5)
    """
    global _ef_cache

    if not USE_LOCAL_MODEL:
        # OpenAI path
        key = f"openai:{EMBEDDING_MODEL}"
        if key not in _ef_cache:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "OPENAI_API_KEY not set. Either add it to .env or set USE_LOCAL_MODEL=true"
                )
            _ef_cache[key] = OpenAIEmbeddingFunction(
                api_key=api_key, model_name=EMBEDDING_MODEL
            )
        return _ef_cache[key]

    # Local path — default to bge-base-en-v1.5 (better than MiniLM for code)
    local_model = os.getenv("LOCAL_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
    key = f"local:{local_model}"
    if key not in _ef_cache:
        if _is_bge(local_model):
            _ef_cache[key] = BGEEmbeddingFunction(local_model)
        else:
            _ef_cache[key] = GenericSentenceTransformerEF(local_model)
    return _ef_cache[key]


# ChromaDB client
_client: Optional[chromadb.PersistentClient] = None


def get_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
    return _client




def get_or_create_collection(collection_name: str) -> chromadb.Collection:
    client = get_client()
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )


def delete_collection(collection_name: str) -> None:
    client = get_client()
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass


#  Indexing
def _make_document_text(chunk: CodeChunk) -> str:
    parts = []
    name = chunk.name
    if name and name != "unknown":
        # Repeat the function name at the top — helps both dense and BM25
        parts.append(f"# {name}")
    parts.append(chunk.text)
    return "\n".join(parts)


def index_chunks(
                chunks: list[CodeChunk],
                collection_name: str,
                overwrite: bool = False,
                verbose: bool = True,
            ) -> int:
    

    if not chunks:
        return 0

    if overwrite:
        delete_collection(collection_name)

    collection = get_or_create_collection(collection_name)

    existing_ids: set[str] = set()
    try:
        existing = collection.get(include=[])
        existing_ids = set(existing["ids"])
    except Exception:
        pass

    new_chunks = [c for c in chunks if c.id not in existing_ids]
    if not new_chunks:
        if verbose:
            print(f"  All {len(chunks)} chunks already indexed in '{collection_name}'")
        return 0

    if verbose:
        model_label = (
            os.getenv("LOCAL_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
            if USE_LOCAL_MODEL else EMBEDDING_MODEL
        )
        print(f"  Indexing {len(new_chunks)} chunks into '{collection_name}' "
              f"[model: {model_label}]...")

    total = 0
    for i in range(0, len(new_chunks), BATCH_SIZE):
        batch = new_chunks[i: i + BATCH_SIZE]
        try:
            collection.add(
                documents=[_make_document_text(c) for c in batch],
                metadatas=[c.to_dict() for c in batch],
                ids=[c.id for c in batch],
            )
            total += len(batch)
            if verbose:
                print(f"    [{total}/{len(new_chunks)}] indexed", end="\r")
            time.sleep(0.05)
        except Exception as e:
            print(f"\n  [warn] batch {i}–{i+BATCH_SIZE} failed: {e}")

    if verbose:
        print(f"\n  Done. {total} chunks indexed.")

    return total


#dwnse retrieval
def dense_search(
    query: str,
    collection_name: str,
    top_k: int = 10,
    where: Optional[dict] = None,
) -> list[dict]:
    """
    Retrieve top-k chunks by cosine similarity.

    For BGE models the query embedding is generated via embed_query()
    which applies the mandatory "query: " prefix. 
    
    For all other models, ChromaDB's standard query_texts path is used.
    """
    collection = get_or_create_collection(collection_name)
    n = min(top_k, collection.count())
    if n == 0:
        return []

    ef = get_embedding_function()

    if hasattr(ef, "embed_query"):
        query_embedding = ef.embed_query(query)
        kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": n,
            "include": ["documents", "metadatas", "distances"],
        }
    else:
        kwargs = {
            "query_texts": [query],
            "n_results": n,
            "include": ["documents", "metadatas", "distances"],
        }

    if where:
        kwargs["where"] = where

    results = collection.query(**kwargs)
    output = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        output.append({
            # "id": f"{meta.get('filepath', '?')}:{meta.get('start_line', '?')}",
            "id": f"{meta.get('filepath', '?')}:{meta.get('start_line', '?')}:{meta.get('name', '')}",
            "text": doc,
            "metadata": meta,
            "score": 1.0 - dist,
        })
    return output


# Collection stats
def collection_stats(collection_name: str) -> dict:
    collection = get_or_create_collection(collection_name)
    count = collection.count()
    sample = []
    if count > 0:
        r = collection.get(limit=3, include=["metadatas"])
        sample = [m.get("name", "?") for m in r["metadatas"]]
    return {"count": count, "sample_names": sample}
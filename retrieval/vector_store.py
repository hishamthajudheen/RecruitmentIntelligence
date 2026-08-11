"""
ChromaDB Vector Store — persists candidate embeddings and supports semantic search.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import chromadb

from utils import get_logger, get_env

logger = get_logger(__name__)

_COLLECTION_NAME = "candidates"
_PERSIST_DIR = os.environ.get("CHROMA_PERSIST_DIR", "./data/chroma")


@lru_cache(maxsize=1)
def get_chroma_client() -> chromadb.PersistentClient:
    Path(_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=_PERSIST_DIR)


@lru_cache(maxsize=1)
def get_collection() -> chromadb.Collection:
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_chunks(chunks: list[dict]) -> None:
    """
    Upsert embedded chunks into ChromaDB.
    Each chunk must have: text, candidate_id, chunk_index, embedding.
    Optional metadata fields forwarded to ChromaDB: location, years_of_experience.

    ChromaDB rejects None values — all metadata fields must be str/int/float/bool.
    - location: stored as lower-case city string (empty string if no location inferred)
    - years_of_experience: always an int >= 0 from the parser; stored as-is.
      The -1 sentinel is preserved as a fallback in case a legacy chunk arrives
      with a None value (should not happen with current ingestion).
    """
    collection = get_collection()
    ids = [f"{c['candidate_id']}__chunk__{c['chunk_index']}" for c in chunks]
    embeddings = [c["embedding"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {
            "candidate_id": c["candidate_id"],
            "chunk_index": c["chunk_index"],
            # location: city/state string, lower-cased by pipeline; empty string if unknown
            "location": c.get("location") or "",
            # years_of_experience: int >= 0; -1 only as legacy fallback for None
            "years_of_experience": c.get("years_of_experience") if c.get("years_of_experience") is not None else -1,
        }
        for c in chunks
    ]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )
    logger.info("Upserted %d chunks to ChromaDB", len(chunks))


def semantic_search(
    query_embedding: list[float],
    top_k: int = 20,
    metadata_filter: dict | None = None,
) -> list[dict]:
    """
    Query ChromaDB with a dense vector.

    Args:
        query_embedding: Dense query vector.
        top_k: Maximum number of results to return.
        metadata_filter: Optional ChromaDB *where* clause dict to restrict
            results to chunks whose metadata matches the filter, e.g.
            ``{"candidate_id": "abc"}`` or
            ``{"$and": [{"industry": "Finance"}, {"location": "NYC"}]}``.

    Returns:
        List of dicts: {candidate_id, score, text}.
    """
    collection = get_collection()
    query_kwargs: dict = dict(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count() or 1),
        include=["documents", "metadatas", "distances"],
    )
    if metadata_filter:
        query_kwargs["where"] = metadata_filter
    results = collection.query(**query_kwargs)

    hits: list[dict] = []
    if not results["ids"] or not results["ids"][0]:
        return hits

    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        # Cosine distance → similarity: 1 - distance
        hits.append({
            "candidate_id": meta["candidate_id"],
            "score": float(1.0 - dist),
            "text": doc,
        })
    return hits


def get_candidate_count() -> int:
    return get_collection().count()


def clear_collection() -> None:
    """Delete the ChromaDB collection and invalidate cached handles so the
    next call to get_collection() creates a fresh one."""
    client = get_chroma_client()
    try:
        client.delete_collection(_COLLECTION_NAME)
    except Exception:
        pass  # collection may not exist yet
    # Bust the cache so the next get_collection() call starts fresh
    get_collection.cache_clear()
    logger.info("ChromaDB collection cleared")

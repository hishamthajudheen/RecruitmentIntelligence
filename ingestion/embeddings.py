"""
Embedding Generation — uses OpenAI text-embedding-3-small.
Replaces the local BAAI/bge-base-en-v1.5 sentence-transformers model.
"""

from __future__ import annotations

from utils import get_openai_client, get_logger

logger = get_logger(__name__)

_EMBED_MODEL = "text-embedding-3-small"
_BATCH_SIZE = 100  # OpenAI allows up to 2048 inputs per call; keep batches manageable


def embed_texts(texts: list[str], batch_size: int = _BATCH_SIZE) -> list[list[float]]:
    """Embed a list of texts using OpenAI text-embedding-3-small."""
    if not texts:
        return []

    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = get_openai_client().embeddings.create(
            model=_EMBED_MODEL,
            input=batch,
        )
        # Response items are ordered to match input order
        batch_embeddings = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
        all_embeddings.extend(batch_embeddings)

    logger.info("Embedded %d texts with %s", len(texts), _EMBED_MODEL)
    return all_embeddings


def embed_query(query: str) -> list[float]:
    """Embed a single query string."""
    return embed_texts([query])[0]


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Add 'embedding' field to each chunk dict.
    chunks: list of dicts with at least 'text' key.
    """
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    for chunk, emb in zip(chunks, embeddings):
        chunk["embedding"] = emb
    return chunks

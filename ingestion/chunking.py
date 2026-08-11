"""
Chunking — splits long resume text into overlapping chunks for dense retrieval.
Uses LangChain's RecursiveCharacterTextSplitter.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils import get_logger

logger = get_logger(__name__)

_CHUNK_SIZE = 500
_CHUNK_OVERLAP = 100


@lru_cache(maxsize=1)
def get_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=_CHUNK_SIZE,
        chunk_overlap=_CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_text(
    text: str,
    candidate_id: str,
    location: str = "",
    years_of_experience: int | None = None,
) -> list[dict]:
    """
    Chunk a single resume text.
    Returns a list of dicts with keys: text, candidate_id, chunk_index,
    location, years_of_experience.
    """
    splitter = get_splitter()
    chunks = splitter.split_text(text)
    return [
        {
            "text": chunk,
            "candidate_id": candidate_id,
            "chunk_index": i,
            "location": location,
            "years_of_experience": years_of_experience,
        }
        for i, chunk in enumerate(chunks)
    ]


def chunk_candidates(candidates: list) -> list[dict]:
    """
    Chunk resume text for all candidates.
    Returns flat list of chunk dicts.
    """
    all_chunks: list[dict] = []
    for c in candidates:
        chunks = chunk_text(
            c.resume_text,
            c.candidate_id,
            location=getattr(c, "location", ""),
            years_of_experience=getattr(c, "years_of_experience", None),
        )
        all_chunks.extend(chunks)
        logger.info("Candidate %s → %d chunks", c.candidate_id[:8], len(chunks))
    return all_chunks

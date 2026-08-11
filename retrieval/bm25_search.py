"""
BM25 Keyword Search — sparse retrieval over resume texts using rank-bm25.
"""

from __future__ import annotations

import re
from typing import Optional

from rank_bm25 import BM25Okapi

from utils import get_logger

logger = get_logger(__name__)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


class BM25Index:
    """In-memory BM25 index over candidate resume texts."""

    def __init__(self) -> None:
        self._corpus: list[str] = []
        self._candidate_ids: list[str] = []
        self._index: Optional[BM25Okapi] = None

    def build(self, candidates: list) -> None:
        """Build BM25 index from a list of Candidate objects."""
        valid = [(c.candidate_id, c.resume_text) for c in candidates if c.resume_text.strip()]
        if not valid:
            logger.warning("BM25 build: no candidates with non-empty resume_text")
            return
        self._candidate_ids = [cid for cid, _ in valid]
        self._corpus = [text for _, text in valid]
        tokenized = [_tokenize(text) for text in self._corpus]
        self._index = BM25Okapi(tokenized)
        logger.info("BM25 index built with %d documents", len(self._corpus))

    def search(
        self,
        query: str,
        top_k: int = 20,
        allowed_ids: set[str] | None = None,
    ) -> list[dict]:
        """
        Return top-k candidates ranked by BM25 score.

        Args:
            query: Query string to search for.
            top_k: Maximum number of results to return.
            allowed_ids: Optional set of candidate_ids to restrict results to.
                When provided, only candidates whose ID is in this set are
                considered — all others are excluded before ranking.  This
                mirrors the metadata_filter applied on the semantic leg so that
                both retrieval legs enforce the same pre-filters.

        Returns:
            List of {candidate_id, score}.
        """
        if self._index is None:
            logger.warning("BM25 index not built — returning empty results")
            return []

        tokens = _tokenize(query)
        scores = self._index.get_scores(tokens)

        # Apply allowlist filter: mask out scores for candidates not in allowed_ids
        if allowed_ids is not None:
            eligible_indices = [
                i for i, cid in enumerate(self._candidate_ids)
                if cid in allowed_ids
            ]
        else:
            eligible_indices = list(range(len(scores)))

        top_indices = sorted(eligible_indices, key=lambda i: scores[i], reverse=True)[:top_k]

        # Normalize scores to [0, 1]
        max_score = max((scores[i] for i in top_indices), default=1.0)
        if max_score == 0:
            max_score = 1.0

        return [
            {
                "candidate_id": self._candidate_ids[i],
                "score": float(scores[i] / max_score),
            }
            for i in top_indices
            if scores[i] > 0
        ]

    def is_ready(self) -> bool:
        return self._index is not None

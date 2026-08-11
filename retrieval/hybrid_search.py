"""
Hybrid Search — fuses semantic (ChromaDB) and keyword (BM25) results using
Reciprocal Rank Fusion (RRF).

RRF formula: rrf_score(d) = Σ 1 / (k + rank(d))
where k=60 is the standard smoothing constant.
"""

from __future__ import annotations

from retrieval.vector_store import semantic_search
from retrieval.bm25_search import BM25Index
from utils import get_logger

logger = get_logger(__name__)

# Standard RRF smoothing constant — reduces the impact of very high ranks.
RRF_K = 60


def _rrf_score(ranks: list[int], k: int = RRF_K) -> float:
    """Compute the Reciprocal Rank Fusion score across one or more rank lists."""
    return sum(1.0 / (k + r) for r in ranks)


def hybrid_search(
    query_embedding: list[float],
    query_text: str,
    bm25_index: BM25Index,
    top_k: int = 20,
    metadata_filter: dict | None = None,
    bm25_allowed_ids: set[str] | None = None,
) -> list[dict]:
    """
    Retrieve top-k candidates using Reciprocal Rank Fusion (RRF).

    Each candidate receives a score derived from its 1-based rank position in
    the semantic list and (independently) in the BM25 list.  Candidates that
    appear in only one list are still scored using that list's rank alone.

    Both retrieval legs apply the same pre-filter so that metadata constraints
    (e.g. location, years of experience) are enforced consistently:
      - Semantic leg: uses ``metadata_filter`` as a ChromaDB ``where`` clause.
      - BM25 leg:     uses ``bm25_allowed_ids`` as an explicit candidate-id
                      allowlist derived from the same constraints.

    Args:
        query_embedding: Dense vector for the semantic leg of the search.
        query_text: Raw query string for the BM25 leg.
        bm25_index: Pre-built BM25Index instance.
        top_k: Number of candidates to return.
        metadata_filter: Optional ChromaDB *where* clause dict, e.g.
            ``{"location": "New York"}`` or
            ``{"$and": [{"industry": "Finance"}, {"location": "NYC"}]}``.
            When provided, the semantic search is restricted to chunks whose
            metadata matches the filter.
        bm25_allowed_ids: Optional set of candidate_ids that are eligible for
            the BM25 leg.  Derived from the same filter criteria as
            ``metadata_filter`` but applied to the in-memory candidate store.

    Returns:
        List of dicts sorted by ``rrf_score`` descending.
        Each item: {candidate_id, semantic_rank, bm25_rank, rrf_score}.
    """
    pool = top_k * 2

    semantic_results = semantic_search(query_embedding, top_k=pool, metadata_filter=metadata_filter)
    bm25_results = bm25_index.search(query_text, top_k=pool, allowed_ids=bm25_allowed_ids)

    # Build rank maps (1-based; lower rank = better match)
    semantic_rank: dict[str, int] = {r["candidate_id"]: idx + 1 for idx, r in enumerate(semantic_results)}
    bm25_rank: dict[str, int] = {r["candidate_id"]: idx + 1 for idx, r in enumerate(bm25_results)}

    # Collect chunk texts per candidate from the semantic leg, preserving the
    # relevance order so the most semantically similar chunks come first.
    semantic_chunks: dict[str, list[str]] = {}
    for r in semantic_results:
        cid = r["candidate_id"]
        text = r.get("text", "")
        if text:
            semantic_chunks.setdefault(cid, []).append(text)

    all_ids = set(semantic_rank) | set(bm25_rank)
    fused: list[dict] = []

    for cid in all_ids:
        ranks = []
        if cid in semantic_rank:
            ranks.append(semantic_rank[cid])
        if cid in bm25_rank:
            ranks.append(bm25_rank[cid])
        fused.append({
            "candidate_id": cid,
            "semantic_rank": semantic_rank.get(cid),
            "bm25_rank": bm25_rank.get(cid),
            "rrf_score": _rrf_score(ranks),
            # Real retrieved chunks ordered by semantic relevance — used by
            # the DeepEval evaluator for accurate contextual metrics.
            "retrieved_chunks": semantic_chunks.get(cid, []),
        })

    fused.sort(key=lambda x: x["rrf_score"], reverse=True)
    return fused[:top_k]

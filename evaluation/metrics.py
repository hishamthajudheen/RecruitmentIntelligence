"""
Evaluation Metrics — Recall@K, Precision@K, MRR, NDCG, and system metrics.
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from models import JobRequirement, RankedCandidate


def recall_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    """Recall@K: fraction of relevant items in top-k retrieved."""
    if not relevant:
        return 0.0
    top_k = set(retrieved[:k])
    return len(relevant & top_k) / len(relevant)


def precision_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    """Precision@K: fraction of top-k retrieved that are relevant."""
    if k == 0:
        return 0.0
    top_k = retrieved[:k]
    return sum(1 for r in top_k if r in relevant) / k


def reciprocal_rank(relevant: set[str], retrieved: list[str]) -> float:
    """Reciprocal Rank: 1 / rank of first relevant result."""
    for i, r in enumerate(retrieved, start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def mean_reciprocal_rank(queries_results: list[tuple[set[str], list[str]]]) -> float:
    """MRR over multiple queries."""
    if not queries_results:
        return 0.0
    return sum(reciprocal_rank(rel, ret) for rel, ret in queries_results) / len(queries_results)


def dcg_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    """Discounted Cumulative Gain@K."""
    gain = 0.0
    for i, r in enumerate(retrieved[:k], start=1):
        if r in relevant:
            gain += 1.0 / math.log2(i + 1)
    return gain


def ndcg_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    """NDCG@K: normalized DCG."""
    ideal_retrieved = list(relevant)[:k]
    idcg = dcg_at_k(relevant, ideal_retrieved, k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(relevant, retrieved, k) / idcg


def skill_coverage(required_skills: list[str], candidate_skills: list[str]) -> float:
    """
    Fraction of required skills covered by the candidate's skill list.

    Uses multi-strategy matching rather than exact equality to bridge
    vocabulary differences between the job agent (verbose phrases like
    "machine learning", "RESTful APIs") and the resume parser (abbreviations
    like "ML", "REST", "CI/CD").

    A required skill is considered covered when any candidate skill satisfies
    at least one of:
      1. Exact lowercase match              ("python" == "python")
      2. Substring containment either way  ("rest" in "restful apis" or vice-versa)
      3. Any word in the required phrase
         matches any word in the candidate  ("machine" in "machine learning"
                                             matches "ml" — after also checking
                                             single-word abbreviation overlap)
      4. Initialism match — the required
         phrase initials equal the candidate ("machine learning" → "ml")
    """
    if not required_skills:
        return 1.0

    def _words(s: str) -> set[str]:
        return {w for w in s.lower().split() if len(w) > 1}

    def _initialism(s: str) -> str:
        """First letter of each word, e.g. 'machine learning' → 'ml'."""
        return "".join(w[0] for w in s.lower().split() if w)

    req_tokens = [s.lower().strip() for s in required_skills]
    cand_tokens = [s.lower().strip() for s in candidate_skills]

    def _matches(req: str, cand: str) -> bool:
        if req == cand:
            return True
        # Full-phrase substring containment
        if req in cand or cand in req:
            return True
        # Any individual word of either side appears in the other full phrase
        if any(w in cand for w in _words(req)):
            return True
        if any(w in req for w in _words(cand)):
            return True
        # Shared content words between the two phrases
        if _words(req) & _words(cand):
            return True
        # Initialism match ("machine learning" → "ml")
        if _initialism(req) == cand or req == _initialism(cand):
            return True
        return False

    covered = sum(
        1 for req in req_tokens
        if any(_matches(req, cand) for cand in cand_tokens)
    )
    return covered / len(req_tokens)


def measure_latency(fn: Callable, *args, **kwargs) -> tuple:
    """Measure execution latency of a callable. Returns (result, latency_seconds)."""
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    latency = time.perf_counter() - start
    return result, latency


def compute_retrieval_metrics(
    relevant: set[str],
    retrieved: list[str],
    k_values: list[int] = None,
) -> dict:
    """Compute all retrieval metrics for a single query."""
    if k_values is None:
        k_values = [5, 10, 20]
    metrics = {}
    for k in k_values:
        metrics[f"recall@{k}"] = recall_at_k(relevant, retrieved, k)
        metrics[f"precision@{k}"] = precision_at_k(relevant, retrieved, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(relevant, retrieved, k)
    metrics["mrr"] = reciprocal_rank(relevant, retrieved)
    return metrics


def compute_search_eval(
    job: "JobRequirement",
    ranked: "list[RankedCandidate]",
) -> dict:
    """
    Compute evaluation metrics directly from a completed search result.
    No ground truth or LLM calls required — everything is derived from the
    ranked candidates and the parsed job requirements.

    Returns a flat dict suitable for display, e.g.:
        {
          "candidates_evaluated": 5,
          "avg_final_score": 0.74,
          "avg_skill_score": 0.81,
          "avg_experience_score": 0.69,
          "avg_technical_score": 0.72,
          "avg_culture_score": 0.65,
          "avg_judge_score": 0.70,
          "top1_skill_coverage": 0.83,
          "avg_skill_coverage": 0.71,
          "strong_hire_count": 2,
          "hire_count": 1,
          "consider_count": 2,
          "do_not_hire_count": 0,
          "score_distribution": {"0.8–1.0": 1, "0.6–0.8": 3, "0.4–0.6": 1, ...},
        }
    """
    if not ranked:
        return {}

    n = len(ranked)

    def avg(attr: str) -> float:
        return round(sum(getattr(rc.score, attr) for rc in ranked) / n, 4)

    # Per-candidate skill coverage (required_skills vs candidate skills)
    required = [s.lower() for s in job.required_skills]
    coverages = [
        skill_coverage(required, [s.lower() for s in rc.candidate.skills])
        for rc in ranked
    ]

    # Score distribution buckets
    buckets = {"0.8–1.0": 0, "0.6–0.8": 0, "0.4–0.6": 0, "0.2–0.4": 0, "0.0–0.2": 0}
    for rc in ranked:
        s = rc.score.final_score
        if s >= 0.8:
            buckets["0.8–1.0"] += 1
        elif s >= 0.6:
            buckets["0.6–0.8"] += 1
        elif s >= 0.4:
            buckets["0.4–0.6"] += 1
        elif s >= 0.2:
            buckets["0.2–0.4"] += 1
        else:
            buckets["0.0–0.2"] += 1

    # Recommendation counts
    rec_counts: dict[str, int] = {}
    for rc in ranked:
        rec = rc.score.recommendation or "Unknown"
        rec_counts[rec] = rec_counts.get(rec, 0) + 1

    return {
        "candidates_evaluated": n,
        "avg_final_score": avg("final_score"),
        "avg_skill_score": avg("skill_score"),
        "avg_experience_score": avg("experience_score"),
        "avg_technical_score": avg("technical_score"),
        "avg_culture_score": avg("culture_score"),
        "avg_judge_score": avg("judge_score"),
        "top1_skill_coverage": round(coverages[0], 4) if coverages else 0.0,
        "avg_skill_coverage": round(sum(coverages) / n, 4) if coverages else 0.0,
        "score_distribution": buckets,
        "recommendation_counts": rec_counts,
    }

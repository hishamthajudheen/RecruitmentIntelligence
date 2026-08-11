"""
Reranker — uses GPT-4o-mini to score candidate-job relevance pairs.
Replaces the local cross-encoder/ms-marco-MiniLM-L-6-v2 model.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from utils import get_openai_client, get_logger

logger = get_logger(__name__)

_RERANK_MODEL = "gpt-4o-mini"
_MAX_WORKERS = 10  # cap concurrent OpenAI calls

_SYSTEM = """You are a recruitment relevance scorer.
Given a job description and a resume excerpt, score how relevant the candidate is for the role.
Return ONLY valid JSON: {"score": <float between 0.0 and 1.0>}
1.0 = perfect match, 0.0 = completely irrelevant."""

_USER = """Job description:
{job}

Resume excerpt:
{resume}

Return only the JSON score."""


def _score_pair(job_description: str, resume_text: str) -> float:
    """Score a single job-resume pair using GPT-4o-mini."""
    try:
        response = get_openai_client().chat.completions.create(
            model=_RERANK_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": _USER.format(
                    job=job_description[:1000],
                    resume=resume_text[:1500],
                )},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        data = json.loads(response.choices[0].message.content or "{}")
        return float(data.get("score", 0.0))
    except Exception as e:
        logger.warning("Reranker scoring failed: %s", e)
        return 0.0


def rerank(
    job_description: str,
    candidates: list[dict],
    candidate_texts: dict[str, str],
    top_k: int = 10,
) -> list[dict]:
    """
    Rerank candidates by GPT-4o-mini relevance scoring (parallelised).

    Args:
        job_description: The raw job description text.
        candidates: List of dicts with at least 'candidate_id'.
        candidate_texts: Map of candidate_id → resume_text.
        top_k: Number of candidates to return after reranking.

    Returns:
        Candidates sorted by rerank_score descending, with 'rerank_score' added.
    """
    valid_candidates = [c for c in candidates if candidate_texts.get(c["candidate_id"])]

    if not valid_candidates:
        return candidates[:top_k]

    logger.info(
        "Reranking %d candidates with %s (parallel, max_workers=%d)...",
        len(valid_candidates), _RERANK_MODEL, _MAX_WORKERS,
    )

    # Score all candidates concurrently — each call is independent.
    with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(valid_candidates))) as executor:
        future_to_candidate = {
            executor.submit(
                _score_pair, job_description, candidate_texts.get(c["candidate_id"], "")
            ): c
            for c in valid_candidates
        }
        for future in as_completed(future_to_candidate):
            candidate = future_to_candidate[future]
            candidate["rerank_score"] = future.result()

    valid_candidates.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)
    return valid_candidates[:top_k]

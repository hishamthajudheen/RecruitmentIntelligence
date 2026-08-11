"""
Ranking Agent — computes the weighted final score from all sub-agent scores.
Model: gpt-4o (for explanation); scoring is deterministic.

Formula:
  final_score = 0.40 * skill_score
              + 0.25 * experience_score
              + 0.20 * technical_score
              + 0.05 * culture_score
              + 0.10 * judge_score
"""

from __future__ import annotations

from models import CandidateScore
from utils import get_logger

logger = get_logger(__name__)

WEIGHTS = {
    "skill_score": 0.40,
    "experience_score": 0.25,
    "technical_score": 0.20,
    "culture_score": 0.05,
    "judge_score": 0.10,
}


def compute_final_score(score: CandidateScore) -> CandidateScore:
    """Compute weighted final score and return updated CandidateScore."""
    final = (
        WEIGHTS["skill_score"] * score.skill_score
        + WEIGHTS["experience_score"] * score.experience_score
        + WEIGHTS["technical_score"] * score.technical_score
        + WEIGHTS["culture_score"] * score.culture_score
        + WEIGHTS["judge_score"] * score.judge_score
    )
    score.final_score = round(final, 4)
    return score


def rank_candidates(scores: list[CandidateScore]) -> list[CandidateScore]:
    """Sort candidates by final_score descending."""
    return sorted(scores, key=lambda s: s.final_score, reverse=True)

"""
Recommendation Agent — generates human-readable hiring recommendations.
Model: gpt-4o-mini
"""

from __future__ import annotations

import json

from models import Candidate, JobRequirement, CandidateScore
from utils import get_openai_client, get_logger

logger = get_logger(__name__)

_SYSTEM = """You are a professional talent advisor writing concise hiring recommendations.
Given the candidate's evaluation scores and profile, write a clear, objective recommendation.
Return ONLY valid JSON:
{
  "recommendation": "<Hire|Strong Hire|Consider|Do Not Hire>",
  "summary": "<3-4 sentence concise recommendation for the recruiter>",
  "strengths": [<list of top 3 strengths>],
  "weaknesses": [<list of top 2 weaknesses>],
  "missing_skills": [<list>]
}"""

_USER = """Role: {role}
Candidate: {name}
Final Score: {final_score:.2f}/1.0
Skill Score: {skill_score:.2f} | Experience: {exp_score:.2f} | Technical: {tech_score:.2f}
Culture: {culture_score:.2f} | Judge: {judge_score:.2f}

Agent-identified strengths: {strengths}
Agent-identified weaknesses: {weaknesses}
Missing skills: {missing_skills}

Write the recommendation and return JSON."""


class RecommendationAgent:
    def generate(
        self, candidate: Candidate, job: JobRequirement, score: CandidateScore
    ) -> CandidateScore:
        """Generate recommendation text and update the CandidateScore in place."""
        response = get_openai_client().chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": _USER.format(
                    role=job.role,
                    name=candidate.name,
                    final_score=score.final_score,
                    skill_score=score.skill_score,
                    exp_score=score.experience_score,
                    tech_score=score.technical_score,
                    culture_score=score.culture_score,
                    judge_score=score.judge_score,
                    strengths=", ".join(score.strengths[:5]),
                    weaknesses=", ".join(score.weaknesses[:3]),
                    missing_skills=", ".join(score.missing_skills[:5]),
                )},
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
        data = json.loads(response.choices[0].message.content or "{}")
        score.recommendation = data.get("recommendation", "Consider")
        score.summary = data.get("summary", "")
        if data.get("strengths"):
            score.strengths = data["strengths"]
        if data.get("weaknesses"):
            score.weaknesses = data["weaknesses"]
        if data.get("missing_skills"):
            score.missing_skills = data["missing_skills"]
        return score

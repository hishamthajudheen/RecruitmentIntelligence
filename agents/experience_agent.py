"""
Experience Evaluation Agent — evaluates candidate experience depth and relevance.
Model: gpt-4o
"""

from __future__ import annotations

import json

from models import Candidate, JobRequirement
from utils import get_openai_client, get_logger

logger = get_logger(__name__)

_SYSTEM = """You are a senior recruiter evaluating candidate work experience.
Evaluate the candidate on:
1. Years of relevant experience vs requirement
2. Career progression (promotions, growth trajectory)
3. Leadership or management exposure
4. Role seniority alignment

Return ONLY valid JSON:
{
  "experience_score": <float 0-10>,
  "years_estimated": <int>,
  "career_progression": "<assessment>",
  "leadership_indicators": [<list>],
  "seniority_alignment": "<junior|mid|senior|staff|executive>",
  "rationale": "<brief explanation>"
}"""

_USER = """Job seniority required: {seniority}
Experience required: {exp_required}

Candidate experience entries:
{experience}

Candidate education:
{education}

Evaluate and return JSON."""


class ExperienceEvaluationAgent:
    def evaluate(self, candidate: Candidate, job: JobRequirement) -> dict:
        response = get_openai_client().chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": _USER.format(
                    seniority=job.seniority,
                    exp_required=job.experience_required,
                    experience="\n".join(candidate.experience[:8]),
                    education="\n".join(candidate.education),
                )},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        data = json.loads(response.choices[0].message.content or "{}")
        data["experience_score"] = float(data.get("experience_score", 0)) / 10.0
        return data

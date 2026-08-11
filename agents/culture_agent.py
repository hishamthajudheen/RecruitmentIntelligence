"""
Culture Fit Agent — evaluates soft skills and organizational fit indicators.
Model: gpt-4o
"""

from __future__ import annotations

import json

from models import Candidate, JobRequirement
from utils import get_openai_client, get_logger

logger = get_logger(__name__)

_SYSTEM = """You are an organizational psychologist and HR expert evaluating culture fit.
Based on the resume and job context, assess:
1. Communication and written articulation (inferred from resume quality)
2. Team collaboration indicators (project mentions, team sizes)
3. Leadership and initiative signals
4. Adaptability (varied industries, tech transitions)

Return ONLY valid JSON:
{
  "culture_score": <float 0-10>,
  "communication_quality": "<poor|fair|good|excellent>",
  "collaboration_signals": [<list>],
  "leadership_signals": [<list>],
  "adaptability_score": <float 0-10>,
  "rationale": "<brief explanation>"
}"""

_USER = """Job role: {role}
Industry: {industry}

Candidate summary:
Name: {name}
Skills: {skills}
Experience:
{experience}
Projects:
{projects}

Evaluate and return JSON."""


class CultureFitAgent:
    def evaluate(self, candidate: Candidate, job: JobRequirement) -> dict:
        response = get_openai_client().chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": _USER.format(
                    role=job.role,
                    industry=job.industry,
                    name=candidate.name,
                    skills=", ".join(candidate.skills[:20]),
                    experience="\n".join(candidate.experience[:5]),
                    projects="\n".join(candidate.projects[:3]),
                )},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        data = json.loads(response.choices[0].message.content or "{}")
        data["culture_score"] = float(data.get("culture_score", 0)) / 10.0
        return data

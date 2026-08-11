"""
Technical Evaluation Agent — evaluates depth of technical knowledge.
Model: gpt-4o
"""

from __future__ import annotations

import json

from models import Candidate, JobRequirement
from utils import get_openai_client, get_logger

logger = get_logger(__name__)

_SYSTEM = """You are a principal engineer conducting a technical screening.
Evaluate the candidate on:
1. Technology stack depth and relevance
2. Architecture and system design knowledge indicators
3. Cloud platform experience (AWS, GCP, Azure)
4. Complexity and scale of projects
5. Technical leadership or open-source contributions

Return ONLY valid JSON:
{
  "technical_score": <float 0-10>,
  "tech_stack_depth": "<shallow|moderate|deep>",
  "architecture_knowledge": "<none|basic|intermediate|advanced>",
  "cloud_experience": [<list of platforms>],
  "notable_projects": [<list>],
  "rationale": "<brief explanation>"
}"""

_USER = """Job role: {role}
Required tech skills: {required}

Candidate skills: {skills}
Candidate projects:
{projects}
Candidate certifications: {certs}
Candidate experience:
{experience}

Evaluate and return JSON."""


class TechnicalEvaluationAgent:
    def evaluate(self, candidate: Candidate, job: JobRequirement) -> dict:
        response = get_openai_client().chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": _USER.format(
                    role=job.role,
                    required=", ".join(job.required_skills),
                    skills=", ".join(candidate.skills),
                    projects="\n".join(candidate.projects[:5]),
                    certs=", ".join(candidate.certifications),
                    experience="\n".join(candidate.experience[:5]),
                )},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        data = json.loads(response.choices[0].message.content or "{}")
        data["technical_score"] = float(data.get("technical_score", 0)) / 10.0
        return data

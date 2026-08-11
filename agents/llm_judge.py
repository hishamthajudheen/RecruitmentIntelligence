"""
LLM Judge Agent — holistic hiring potential evaluation.
Model: gpt-4o
"""

from __future__ import annotations

import json

from models import Candidate, JobRequirement
from utils import get_openai_client, get_logger

logger = get_logger(__name__)

_SYSTEM = """You are a senior hiring manager making a final holistic judgment about a candidate.
Given all available information, evaluate:
1. Overall hiring potential (would you hire this person?)
2. Growth trajectory and learning agility
3. Professional maturity and reliability signals
4. Soft skills inferred from resume quality and career narrative

Return ONLY valid JSON:
{
  "judge_score": <float 0-10>,
  "hire_recommendation": "<strong_yes|yes|maybe|no>",
  "growth_potential": "<low|moderate|high|exceptional>",
  "professional_maturity": "<junior|developing|mature|senior>",
  "key_strengths": [<list of top 3>],
  "key_weaknesses": [<list of top 2>],
  "overall_summary": "<2-3 sentence hiring summary>"
}"""

_USER = """Role: {role} ({seniority})
Required skills: {required}

Candidate: {name}
Skills: {skills}
Experience:
{experience}
Education: {education}
Projects: {projects}
Certifications: {certs}

Make your holistic judgment and return JSON."""


class LLMJudgeAgent:
    def evaluate(self, candidate: Candidate, job: JobRequirement) -> dict:
        response = get_openai_client().chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": _USER.format(
                    role=job.role,
                    seniority=job.seniority,
                    required=", ".join(job.required_skills),
                    name=candidate.name,
                    skills=", ".join(candidate.skills[:25]),
                    experience="\n".join(candidate.experience[:6]),
                    education=", ".join(candidate.education),
                    projects="\n".join(candidate.projects[:3]),
                    certs=", ".join(candidate.certifications),
                )},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        data = json.loads(response.choices[0].message.content or "{}")
        data["judge_score"] = float(data.get("judge_score", 0)) / 10.0
        return data

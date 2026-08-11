"""
Skill Matching Agent — evaluates how well a candidate's skills match the job requirements.
Model: gpt-4o
"""

from __future__ import annotations

import json

from models import Candidate, JobRequirement
from utils import get_openai_client, get_logger

logger = get_logger(__name__)

_SYSTEM = """You are an expert technical recruiter evaluating skill alignment.
Given a job requirement and a candidate profile, evaluate:
1. Coverage of required skills
2. Coverage of preferred skills
3. Transferable skills
4. Missing skills

Return ONLY valid JSON:
{
  "skill_score": <float 0-10>,
  "required_skills_matched": [<list of matched required skills>],
  "preferred_skills_matched": [<list of matched preferred skills>],
  "transferable_skills": [<list>],
  "missing_skills": [<list>],
  "rationale": "<brief explanation>"
}"""

_USER = """Job Role: {role}
Required Skills: {required}
Preferred Skills: {preferred}

Candidate Skills: {skills}
Candidate Experience Summary:
{experience}

Evaluate and return JSON."""


class SkillMatchingAgent:
    def evaluate(self, candidate: Candidate, job: JobRequirement) -> dict:
        response = get_openai_client().chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": _USER.format(
                    role=job.role,
                    required=", ".join(job.required_skills),
                    preferred=", ".join(job.preferred_skills),
                    skills=", ".join(candidate.skills),
                    experience="\n".join(candidate.experience[:5]),
                )},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        data = json.loads(response.choices[0].message.content or "{}")
        # Normalize score to 0-1
        data["skill_score"] = float(data.get("skill_score", 0)) / 10.0
        data["missing_skills"] = data.get("missing_skills", [])
        return data

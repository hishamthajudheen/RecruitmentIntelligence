"""
Job Understanding Agent — parses raw job descriptions into structured JobRequirement.
Model: gpt-4o-mini

In addition to the existing fields (role, skills, etc.) the agent now also extracts:
  location            — city-level hiring location (understands broken English, abbreviations,
                        colloquial region names like "Bay Area", "NCR", "tri-state area")
  min_years_of_experience — integer minimum years, derived from explicit counts ("5+ years"),
                        seniority keywords ("senior" → 5, "junior" → 1, etc.), or prose
                        ("decade of experience" → 10).  null when genuinely unspecified.
"""

from __future__ import annotations

import json
from typing import Optional

from models import JobRequirement
from utils import get_openai_client, get_logger

logger = get_logger(__name__)

_SYSTEM = """You are a precise job description analyst.
Extract structured information from the raw job description text and return ONLY valid JSON
with exactly these keys:

  role                    — string: job title / role name
  seniority               — string: seniority level (e.g. "Junior", "Mid", "Senior", "Lead", "Staff")
  required_skills         — list of strings: must-have skills
  preferred_skills        — list of strings: nice-to-have skills
  experience_required     — string: raw experience requirement as written (e.g. "5+ years")
  education_required      — string: education requirement if stated
  industry                — string: primary industry domain
  location                — string: the city (or closest known city) where the role is based.
                            Examples of what to return:
                              "based in Mumbai"            → "Mumbai"
                              "NCR region"                 → "Delhi"
                              "Bay Area"                   → "San Francisco"
                              "tri-state area"             → "New York"
                              "NYC"                        → "New York"
                              "Bengaluru" / "Bangalore"    → "Bangalore"
                              "remote" with no city        → ""
                              no location mentioned        → ""
                            Always return the most widely recognised English city name.
                            Return empty string if the role is remote-only or no location is given.
  min_years_of_experience — integer or null: the MINIMUM number of years of professional
                            experience required. Derive from:
                              • Explicit counts: "5+ years" → 5, "at least 3 years" → 3,
                                "5-8 years" → 5 (lower bound), "10 yrs exp" → 10
                              • Prose: "decade of experience" → 10, "several years" → 3
                              • Seniority when no count is present:
                                  intern / trainee / fresher / entry-level → 0
                                  junior / associate                       → 1
                                  mid / mid-level / intermediate           → 3
                                  senior / sr / experienced / lead         → 5
                                  staff / principal / director             → 8
                                  vp / head of / c-level / executive       → 10
                              • 0 and intern/fresher map to null (no lower-bound filter needed).
                            Return null when no experience requirement is stated at all.

RULES:
- Handle broken English, abbreviations, regional names, and typos gracefully.
- Every list value must be a plain string.
- If a field is absent or unclear return empty string, empty list, or null as appropriate.
- Do NOT include explanation text — return only the JSON object."""

_USER = "Job description:\n\n{text}\n\nReturn only the JSON object."


class JobUnderstandingAgent:
    def parse(self, job_description: str) -> JobRequirement:
        """Convert a free-text job description into a structured JobRequirement."""
        response = get_openai_client().chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": _USER.format(text=job_description[:4000])},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        data = json.loads(content)

        # Coerce min_years_of_experience to int | None
        raw_yoe = data.get("min_years_of_experience")
        if raw_yoe is None or str(raw_yoe).strip().lower() in ("null", "none", "unknown", ""):
            min_yoe: Optional[int] = None
        else:
            try:
                min_yoe = max(0, int(float(str(raw_yoe))))
            except (ValueError, TypeError):
                min_yoe = None
        # 0 means intern/entry — no lower-bound filter needed
        if min_yoe == 0:
            min_yoe = None

        # Normalise location to lower-case city name
        raw_loc = data.get("location", "")
        if not isinstance(raw_loc, str):
            raw_loc = ""
        location = raw_loc.strip().lower()

        return JobRequirement(
            role=data.get("role", ""),
            seniority=data.get("seniority", ""),
            required_skills=data.get("required_skills", []),
            preferred_skills=data.get("preferred_skills", []),
            experience_required=data.get("experience_required", ""),
            education_required=data.get("education_required", ""),
            industry=data.get("industry", ""),
            location=location,
            min_years_of_experience=min_yoe,
            raw_description=job_description,
        )

"""Shared Pydantic models."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field, field_validator


class Candidate(BaseModel):
    candidate_id: str
    name: str = ""
    email: str = ""
    skills: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    experience: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    industry: str = ""
    location: str = ""
    years_of_experience: Optional[int] = None
    resume_text: str = ""


class JobRequirement(BaseModel):
    role: str = ""
    seniority: str = ""
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    experience_required: str = ""
    education_required: str = ""
    industry: str = ""
    location: str = ""
    min_years_of_experience: Optional[int] = None
    raw_description: str = ""


class CandidateScore(BaseModel):
    candidate_id: str
    retrieval_score: float = 0.0
    skill_score: float = 0.0
    experience_score: float = 0.0
    technical_score: float = 0.0
    culture_score: float = 0.0
    judge_score: float = 0.0
    rerank_score: float = 0.0
    final_score: float = 0.0
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    recommendation: str = ""
    missing_skills: list[str] = Field(default_factory=list)
    summary: str = ""
    retrieved_chunks: list[str] = Field(default_factory=list)


class RankedCandidate(BaseModel):
    candidate: Candidate
    score: CandidateScore


class BiasAuditResult(BaseModel):
    candidate_id: str
    candidate_name: str = ""
    bias_detected: bool = False
    bias_types: list[str] = Field(default_factory=list)
    severity: str = "none"  # none | low | medium | high
    flagged_statements: list[str] = Field(default_factory=list)
    fairness_score: float = 10.0  # 0–10
    recommendations: list[str] = Field(default_factory=list)
    audit_summary: str = ""

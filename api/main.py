"""FastAPI backend — recruitment pipeline REST API.
Run with: uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Optional

import aiofiles
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from pipeline import RecruitmentPipeline
from models import Candidate, RankedCandidate
from guardrails import QueryGuardrails, GuardrailViolation
from utils import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="AI Resume Intelligence API",
    description="End-to-end AI recruitment platform — candidate matching & evaluation.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline: RecruitmentPipeline | None = None
_UPLOAD_DIR = Path("./resumes/uploads")
_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def get_pipeline() -> RecruitmentPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RecruitmentPipeline()
    return _pipeline


_guardrails = QueryGuardrails()


class MatchRequest(BaseModel):
    job_description: str
    top_k_retrieval: int = 20
    top_k_eval: int = 10
    top_k_final: int = 5

    @field_validator("job_description")
    @classmethod
    def validate_job_description(cls, v: str) -> str:
        try:
            result = _guardrails.validate(v)
            return result.sanitised_text
        except GuardrailViolation as exc:
            raise ValueError(f"[{exc.code}] {exc.detail}") from exc


class IngestRequest(BaseModel):
    source: str  # "directory" | "csv"
    path: str


class HealthResponse(BaseModel):
    status: str
    candidate_count: int


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    return HealthResponse(status="ok", candidate_count=get_pipeline().candidate_count)


@app.post("/upload-resume", tags=["Ingestion"])
async def upload_resume(file: UploadFile = File(...)):
    if file.content_type not in {"application/pdf", "text/plain"}:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                            detail="Only PDF and TXT files are supported.")
    dest = _UPLOAD_DIR / (file.filename or "resume.pdf")
    async with aiofiles.open(dest, "wb") as out:
        await out.write(await file.read())
    try:
        count = get_pipeline().ingest_file(dest)
        return {"message": f"Ingested {count} candidate(s)", "file": file.filename}
    except Exception as e:
        logger.error("Failed to ingest %s: %s", file.filename, e)
        raise HTTPException(status_code=500, detail="Failed to process resume. Please try again.")


@app.post("/ingest", tags=["Ingestion"])
async def ingest_resumes(req: IngestRequest):
    source_path = Path(req.path)
    if not source_path.exists():
        raise HTTPException(status_code=404, detail=f"Path not found: {req.path}")
    try:
        pipeline = get_pipeline()
        if req.source == "directory":
            count = pipeline.ingest_directory(source_path)
        elif req.source == "csv":
            count = pipeline.ingest_csv(source_path)
        else:
            raise HTTPException(status_code=400, detail="source must be 'directory' or 'csv'")
        return {"message": f"Ingested {count} candidates", "total": pipeline.candidate_count}
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Ingestion failed: %s", e)
        raise HTTPException(status_code=500, detail="Ingestion failed. Check server logs.")


@app.post("/match-candidates", tags=["Matching"])
async def match_candidates(req: MatchRequest):
    pipeline = get_pipeline()
    if pipeline.candidate_count == 0:
        raise HTTPException(status_code=400, detail="No candidates in system. Upload resumes first.")
    try:
        ranked, inferred_filters, bias_results = pipeline.match_candidates(
            job_description=req.job_description,
            top_k_retrieval=req.top_k_retrieval,
            top_k_eval=req.top_k_eval,
            top_k_final=req.top_k_final,
        )
        return {
            "total_ranked": len(ranked),
            "inferred_filters": inferred_filters,
            "ranked_candidates": [_serialize_ranked(rc) for rc in ranked],
            "bias_audit": [r.model_dump() for r in bias_results],
        }
    except GuardrailViolation as exc:
        logger.warning("Guardrail violation in /match-candidates: [%s] %s", exc.code, exc.detail)
        raise HTTPException(status_code=400, detail=f"[{exc.code}] {exc.detail}")
    except Exception as e:
        logger.error("Matching failed: %s", e)
        raise HTTPException(status_code=500, detail="Matching pipeline failed. Check server logs.")


@app.get("/candidate/{candidate_id}", tags=["Candidates"])
async def get_candidate(candidate_id: str):
    candidate = get_pipeline().get_candidate(candidate_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="Candidate not found.")
    return candidate.model_dump()


@app.get("/analytics", tags=["Analytics"])
async def get_analytics():
    candidates = get_pipeline().get_all_candidates()
    if not candidates:
        return {"message": "No candidates available", "analytics": {}}

    from collections import Counter
    skills = [s for c in candidates for s in c.skills]
    industries = [c.industry or "Unknown" for c in candidates]
    locations = [c.location or "Unknown" for c in candidates]
    return {
        "total_candidates": len(candidates),
        "top_skills": Counter(skills).most_common(20),
        "industry_distribution": dict(Counter(industries)),
        "location_distribution": dict(Counter(locations)),
    }


def _serialize_ranked(rc: RankedCandidate) -> dict:
    return {
        "candidate_id": rc.candidate.candidate_id,
        "name": rc.candidate.name,
        "email": rc.candidate.email,
        "skills": rc.candidate.skills,
        "location": rc.candidate.location,
        "industry": rc.candidate.industry,
        "years_of_experience": rc.candidate.years_of_experience,
        "final_score": rc.score.final_score,
        "skill_score": rc.score.skill_score,
        "experience_score": rc.score.experience_score,
        "technical_score": rc.score.technical_score,
        "culture_score": rc.score.culture_score,
        "judge_score": rc.score.judge_score,
        "rerank_score": rc.score.rerank_score,
        "recommendation": rc.score.recommendation,
        "summary": rc.score.summary,
        "strengths": rc.score.strengths,
        "weaknesses": rc.score.weaknesses,
        "missing_skills": rc.score.missing_skills,
    }

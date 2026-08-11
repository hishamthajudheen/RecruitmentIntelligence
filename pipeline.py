"""Pipeline orchestrator — ingestion → retrieval → evaluation → ranking."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from models import Candidate, JobRequirement, CandidateScore, RankedCandidate, BiasAuditResult
from ingestion.parser import parse_resume_file, parse_resumes_from_directory, parse_resumes_from_csv, parse_resume_from_text
from ingestion.cleaner import clean_candidates
from ingestion.chunking import chunk_candidates
from ingestion.embeddings import embed_chunks, embed_query
from retrieval.vector_store import upsert_chunks, get_candidate_count
from retrieval.bm25_search import BM25Index
from retrieval.hybrid_search import hybrid_search
from retrieval.reranker import rerank
from agents.job_agent import JobUnderstandingAgent
from agents.graph import evaluation_graph, EvalState
from agents.ranking_agent import rank_candidates
from agents.bias_agent import BiasDetectionAgent
from storage.candidate_store import load_candidates, save_candidates
from guardrails import QueryGuardrails, GuardrailViolation
from utils import get_logger

logger = get_logger(__name__)


def _build_metadata_filter(job: "JobRequirement") -> dict | None:
    """Build a ChromaDB where-clause from job constraints, or None if none apply."""
    clauses: list[dict] = []
    if job.location:
        clauses.append({"location": {"$eq": job.location}})
    if job.min_years_of_experience is not None and job.min_years_of_experience > 0:
        clauses.append({"years_of_experience": {"$gte": job.min_years_of_experience}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _build_bm25_allowed_ids(job: "JobRequirement", candidates: dict) -> set[str] | None:
    """Return the set of candidate_ids that pass the metadata filter for the BM25 leg."""
    needs_location = bool(job.location)
    needs_yoe = job.min_years_of_experience is not None and job.min_years_of_experience > 0

    if not needs_location and not needs_yoe:
        return None

    allowed: set[str] = set()
    for cid, c in candidates.items():
        if needs_location:
            if not c.location or c.location != job.location:
                continue
        if needs_yoe:
            yoe = c.years_of_experience
            if yoe is None or yoe < job.min_years_of_experience:
                continue
        allowed.add(cid)

    logger.info("BM25 pre-filter: %d / %d candidates pass (location=%r, min_yoe=%r)",
                len(allowed), len(candidates), job.location or None, job.min_years_of_experience)
    return allowed


class RecruitmentPipeline:
    def __init__(self) -> None:
        self._candidates: dict[str, Candidate] = {}
        self._bm25 = BM25Index()
        self._bm25_dirty = False
        self._last_job: Optional[JobRequirement] = None
        self._last_ingest_duplicates: int = 0
        self._job_agent = JobUnderstandingAgent()
        self._graph = evaluation_graph
        self._guardrails = QueryGuardrails()
        self._bias_agent = BiasDetectionAgent()
        self.load_candidates_from_store(load_candidates())

    def ingest_directory(self, directory: Path) -> dict:
        raw, failed = parse_resumes_from_directory(directory)
        if failed:
            logger.warning("%d file(s) skipped due to parse errors: %s", len(failed), ", ".join(failed))
        ingested = self._ingest_candidates(raw)
        return {
            "ingested": ingested,
            "failed": failed,
            "duplicates_dropped": self._last_ingest_duplicates,
            "total": self.candidate_count,
        }

    def ingest_csv(self, csv_path: Path) -> int:
        return self._ingest_candidates(parse_resumes_from_csv(csv_path))

    def ingest_file(self, file_path: Path) -> int:
        return self._ingest_candidates([parse_resume_file(file_path)])

    def ingest_text(self, resume_text: str) -> tuple[int, Candidate]:
        candidate = parse_resume_from_text(resume_text)
        return self._ingest_candidates([candidate]), candidate

    def _ingest_candidates(self, candidates: list[Candidate]) -> int:
        if not candidates:
            return 0
        cleaned, duplicates_dropped = clean_candidates(candidates)
        for c in cleaned:
            c.location = c.location.strip().lower()
        self._last_ingest_duplicates = duplicates_dropped
        if duplicates_dropped:
            logger.warning("%d candidate(s) dropped as duplicates (same email address)", duplicates_dropped)
        for c in cleaned:
            self._candidates[c.candidate_id] = c

        chunks = chunk_candidates(cleaned)
        upsert_chunks(embed_chunks(chunks))
        self._bm25_dirty = True
        save_candidates(self.get_all_candidates())
        logger.info("Ingested %d candidates; %d duplicate(s) dropped; total in store: %d",
                    len(cleaned), duplicates_dropped, len(self._candidates))
        return len(cleaned)

    def _ensure_bm25(self) -> None:
        if self._bm25_dirty:
            self._bm25.build(list(self._candidates.values()))
            self._bm25_dirty = False

    def load_candidates_from_store(self, candidates: list[Candidate]) -> None:
        for c in candidates:
            self._candidates[c.candidate_id] = c
        if candidates:
            self._bm25_dirty = True

    def match_candidates(
        self,
        job_description: str,
        top_k_retrieval: int = 20,
        top_k_eval: int = 10,
        top_k_final: int = 5,
        run_bias_audit: bool = True,
    ) -> tuple[list[RankedCandidate], dict, list[BiasAuditResult]]:
        guardrail_result = self._guardrails.validate(job_description)
        job_description = guardrail_result.sanitised_text
        if guardrail_result.warnings:
            logger.warning("Job description guardrail warnings: %s", "; ".join(guardrail_result.warnings))

        logger.info("Parsing job description...")
        job: JobRequirement = self._job_agent.parse(job_description)
        self._last_job = job

        metadata_filter = _build_metadata_filter(job)
        bm25_allowed_ids = _build_bm25_allowed_ids(job, self._candidates)

        self._ensure_bm25()
        logger.info("Embedding query and running hybrid retrieval...")
        query_embedding = embed_query(job_description)
        hybrid_results = hybrid_search(
            query_embedding, job_description, self._bm25,
            top_k=top_k_retrieval,
            metadata_filter=metadata_filter,
            bm25_allowed_ids=bm25_allowed_ids,
        )

        logger.info("Reranking %d candidates...", len(hybrid_results))
        retrieved_ids = {hit["candidate_id"] for hit in hybrid_results}
        candidate_texts = {
            cid: self._candidates[cid].resume_text
            for cid in retrieved_ids if cid in self._candidates
        }
        reranked = rerank(job_description, hybrid_results, candidate_texts, top_k=top_k_eval)

        logger.info("Running multi-agent evaluation on top %d candidates...", len(reranked))
        scores: list[CandidateScore] = []
        for hit in reranked:
            cid = hit["candidate_id"]
            candidate = self._candidates.get(cid)
            if not candidate:
                continue
            score, skipped = self._evaluate_candidate(candidate, job, hit)
            if skipped:
                logger.info("Candidate %s excluded (below skip threshold)", cid[:8])
                continue
            scores.append(score)

        ranked_scores = rank_candidates(scores)[:top_k_final]
        result: list[RankedCandidate] = [
            RankedCandidate(candidate=self._candidates[s.candidate_id], score=s)
            for s in ranked_scores
        ]
        logger.info("Returning top %d ranked candidates", len(result))

        inferred_filters_dict = {
            "location": job.location or None,
            "min_years_of_experience": job.min_years_of_experience,
        }

        bias_results: list[BiasAuditResult] = []
        if run_bias_audit and result:
            logger.info("Running bias audit on %d candidates...", len(result))
            try:
                bias_results = self._bias_agent.audit_ranked(result)
                flagged = sum(1 for r in bias_results if r.bias_detected)
                logger.info("Bias audit complete — %d/%d candidates flagged.", flagged, len(bias_results))
            except Exception as exc:
                logger.error("Bias audit failed: %s", exc)

        return result, inferred_filters_dict, bias_results

    def _evaluate_candidate(self, candidate: Candidate, job: JobRequirement, hit: dict) -> tuple[CandidateScore, bool]:
        initial_state: EvalState = {
            "candidate": candidate,
            "job": job,
            "hit": hit,
            "skill_output": {},
            "exp_output": {},
            "tech_output": {},
            "culture_output": {},
            "judge_output": {},
            "score": CandidateScore(candidate_id=candidate.candidate_id),
            "skipped": False,
        }
        final_state = self._graph.invoke(initial_state)
        return final_state["score"], final_state.get("skipped", False)

    @property
    def last_job(self) -> Optional[JobRequirement]:
        return self._last_job

    def get_candidate(self, candidate_id: str) -> Optional[Candidate]:
        return self._candidates.get(candidate_id)

    def get_all_candidates(self) -> list[Candidate]:
        return list(self._candidates.values())

    @property
    def candidate_count(self) -> int:
        return len(self._candidates)

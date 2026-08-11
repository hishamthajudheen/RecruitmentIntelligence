"""Bias Detection Agent — scans evaluation results for demographic bias signals."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from models import BiasAuditResult, Candidate, CandidateScore, RankedCandidate
from utils import get_openai_client, get_logger

logger = get_logger(__name__)

_SYSTEM = """You are a fairness and bias auditor for AI hiring systems.
Review the candidate evaluation for potential bias signals.
IMPORTANT: Do NOT penalize candidates for demographic attributes.
Identify if any scoring or reasoning may be influenced by:
  - Gender indicators (pronouns, gendered language)
  - Age indicators (graduation year, years of experience framing)
  - Language/accent bias

Return ONLY valid JSON:
{
  "bias_detected": <true|false>,
  "bias_types": [<list of bias types detected>],
  "severity": "<none|low|medium|high>",
  "flagged_statements": [<list of potentially biased statements>],
  "fairness_score": <float 0-10, 10 = fully fair>,
  "recommendations": [<list of corrective actions>],
  "audit_summary": "<brief summary>"
}"""

_USER = """Recommendation: {recommendation}
Summary: {summary}
Strengths listed: {strengths}
Weaknesses listed: {weaknesses}

Audit for bias and return JSON."""


class BiasDetectionAgent:
    def audit(self, candidate: Candidate, score: CandidateScore) -> BiasAuditResult:
        try:
            response = get_openai_client().chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": _USER.format(
                        recommendation=score.recommendation,
                        summary=score.summary,
                        strengths=", ".join(score.strengths),
                        weaknesses=", ".join(score.weaknesses),
                    )},
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
            data = json.loads(response.choices[0].message.content or "{}")
        except Exception as exc:
            logger.error("BiasDetectionAgent.audit failed for %s: %s", candidate.candidate_id[:8], exc)
            data = {}

        return BiasAuditResult(
            candidate_id=candidate.candidate_id,
            candidate_name=candidate.name,
            bias_detected=bool(data.get("bias_detected", False)),
            bias_types=data.get("bias_types") or [],
            severity=data.get("severity", "none"),
            flagged_statements=data.get("flagged_statements") or [],
            fairness_score=float(data.get("fairness_score", 10.0)),
            recommendations=data.get("recommendations") or [],
            audit_summary=data.get("audit_summary", ""),
        )

    def audit_ranked(self, ranked: list[RankedCandidate], max_workers: int = 3) -> list[BiasAuditResult]:
        """Audit all ranked candidates in parallel, preserving order."""
        if not ranked:
            return []

        results: dict[str, BiasAuditResult] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(self.audit, rc.candidate, rc.score): rc.candidate.candidate_id
                for rc in ranked
            }
            for future in as_completed(futures):
                cid = futures[future]
                try:
                    results[cid] = future.result()
                except Exception as exc:
                    logger.error("Bias audit future failed for %s: %s", cid[:8], exc)
                    results[cid] = BiasAuditResult(candidate_id=cid, audit_summary="Audit failed — see server logs.")

        return [results[rc.candidate.candidate_id] for rc in ranked if rc.candidate.candidate_id in results]

    def audit_all(self, candidates: list[Candidate], scores: list[CandidateScore]) -> list[dict]:
        """Legacy batch audit returning raw dicts."""
        cid_map = {c.candidate_id: c for c in candidates}
        return [
            self.audit(cid_map[score.candidate_id], score).model_dump()
            for score in scores
            if score.candidate_id in cid_map
        ]

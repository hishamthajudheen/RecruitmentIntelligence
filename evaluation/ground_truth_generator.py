"""
Ground Truth Generator — uses gpt-4o to produce high-quality expected outputs
for DeepEval test cases where no human-authored ground truth exists.

gpt-4o is deliberately chosen here as it is stronger than the gpt-4o-mini
agents under evaluation, ensuring ground truth labels are of higher quality
than the outputs being assessed.
"""

from __future__ import annotations

from models import Candidate, JobRequirement
from utils import get_openai_client, get_logger

logger = get_logger(__name__)

_SYSTEM = """You are a principal technical recruiter and hiring expert.
Given a job description and a candidate's full profile, write the ideal
evaluation summary that a perfect recruiter would produce.

Your output is used as *ground truth* to benchmark automated AI evaluations.
Be specific, concise, and accurate.  Base your assessment only on the information provided.

Return your answer as a plain paragraph (2–4 sentences) with no JSON, no bullet points."""

_USER = """Job Role: {role} ({seniority})
Required Skills: {required}
Preferred Skills: {preferred}
Experience Required: {exp_required}

Candidate: {name}
Skills: {skills}
Experience:
{experience}
Education: {education}
Projects: {projects}
Certifications: {certs}

Write the ideal recruiter evaluation summary for this candidate against this role."""


def generate_ground_truth(
    candidate: Candidate,
    job: JobRequirement,
) -> str:
    """
    Call gpt-4o to produce a reference-quality recruiter summary for a
    (candidate, job) pair.  Used as ``expected_output`` in DeepEval test cases.

    Returns a plain-text string.  On error returns an empty string so that
    callers can still run metrics that do not require expected_output.
    """
    try:
        response = get_openai_client().chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": _SYSTEM},
                {
                    "role": "user",
                    "content": _USER.format(
                        role=job.role,
                        seniority=job.seniority,
                        required=", ".join(job.required_skills),
                        preferred=", ".join(job.preferred_skills),
                        exp_required=job.experience_required,
                        name=candidate.name,
                        skills=", ".join(candidate.skills[:25]),
                        experience="\n".join(candidate.experience[:6]),
                        education=", ".join(candidate.education),
                        projects="\n".join(candidate.projects[:3]),
                        certs=", ".join(candidate.certifications),
                    ),
                },
            ],
            temperature=0.1,
            max_tokens=300,
        )
        return (response.choices[0].message.content or "").strip()
    except Exception as exc:
        logger.error("Ground-truth generation failed for %s: %s", candidate.candidate_id[:8], exc)
        return ""


def generate_ground_truths_batch(
    candidates: list[Candidate],
    job: JobRequirement,
    max_workers: int = 3,
) -> list[str]:
    """
    Generate ground-truth summaries for a list of candidates against one job.

    Calls are dispatched concurrently using a ThreadPoolExecutor so that all
    candidates are scored in parallel rather than sequentially, cutting the
    wall-clock time from O(N * latency) to O(latency).

    Returns a list of strings in the same order as ``candidates``.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    logger.info(
        "Generating ground truths for %d candidates (role: %s) using gpt-4o [parallel, max_workers=%d]…",
        len(candidates),
        job.role,
        max_workers,
    )

    # Use a dict to preserve insertion order after futures complete out-of-order
    results: list[str] = [""] * len(candidates)

    with ThreadPoolExecutor(max_workers=min(max_workers, len(candidates))) as executor:
        future_to_idx = {
            executor.submit(generate_ground_truth, candidate, job): idx
            for idx, candidate in enumerate(candidates)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            results[idx] = future.result()
            logger.debug(
                "Ground truth generated for %s (%d chars)",
                candidates[idx].candidate_id[:8],
                len(results[idx]),
            )

    return results

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import StateGraph, END, START
from langgraph.types import Send

from models import Candidate, CandidateScore, JobRequirement
from agents.ranking_agent import compute_final_score
from utils import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Threshold below which a candidate is short-circuited (no LLM calls).
#
# RRF scores range from 0 to ~0.033 (max = 2/(RRF_K+1) = 2/61 when a
# candidate ranks #1 in both retrieval legs).  The old value of 0.02 was
# calibrated for the previous linear hybrid score (range 0–1) and was never
# updated when RRF replaced it — causing any candidate that appeared in only
# one retrieval leg to always be skipped (one-list max ≈ 0.0164 < 0.02).
#
# 0.005 sits well below the lowest realistic RRF score so that the skip
# path only fires for candidates with near-zero retrieval signal.
# ---------------------------------------------------------------------------
_SKIP_THRESHOLD = 0.005


# ---------------------------------------------------------------------------
# Graph state schema
# ---------------------------------------------------------------------------


class EvalState(TypedDict):
    # ── inputs ──────────────────────────────────────────────────────────────
    candidate: Candidate
    job: JobRequirement
    hit: dict  # {"candidate_id": ..., "rrf_score": ..., "rerank_score": ..., "retrieved_chunks": [...]}

    # ── per-agent raw outputs (full dicts — useful for DeepEval) ────────────
    skill_output: dict
    exp_output: dict
    tech_output: dict
    culture_output: dict
    judge_output: dict

    # ── assembled score (written by rank_node, finalised by rec_node) ───────
    score: CandidateScore

    # ── control flag ────────────────────────────────────────────────────────
    skipped: bool


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def route_node(state: EvalState) -> dict:
    """
    Entry node — initialises all per-agent output slots to empty dicts so
    every key exists in state before the conditional edge fires.
    The routing decision itself is made by ``_route_edge`` below.
    """
    return {
        "skill_output": {},
        "exp_output": {},
        "tech_output": {},
        "culture_output": {},
        "judge_output": {},
        "skipped": False,
    }


def skip_node(state: EvalState) -> dict:
    """Short-circuit path — marks candidate as skipped, no LLM calls made."""
    logger.info(
        "Skipping candidate %s — rrf_score=%.4f below threshold %.2f",
        state["candidate"].candidate_id[:8],
        state["hit"].get("rrf_score", 0.0),
        _SKIP_THRESHOLD,
    )
    return {"skipped": True}


def _route_edge(state: EvalState) -> str | list[Send]:
    """
    Conditional edge function — called after route_node completes.

    Returns ``"skip"`` when rrf_score is below the threshold so the graph
    routes to skip_node with no LLM calls.

    Returns a ``list[Send]`` to fan out to all 5 agent nodes concurrently
    when the candidate passes the threshold.  LangGraph executes Send-
    dispatched nodes in parallel and joins them automatically before rank.
    """
    rrf = state["hit"].get("rrf_score", 1.0)
    if rrf < _SKIP_THRESHOLD:
        return "skip"
    return [
        Send("skill", dict(state)),
        Send("exp", dict(state)),
        Send("tech", dict(state)),
        Send("culture", dict(state)),
        Send("judge", dict(state)),
    ]


def skill_node(state: EvalState) -> dict:
    from agents.skill_agent import SkillMatchingAgent

    try:
        output = SkillMatchingAgent().evaluate(state["candidate"], state["job"])
    except Exception as e:
        logger.error(
            "skill_node failed for %s: %s", state["candidate"].candidate_id[:8], e
        )
        output = {}
    return {"skill_output": output}


def exp_node(state: EvalState) -> dict:
    from agents.experience_agent import ExperienceEvaluationAgent

    try:
        output = ExperienceEvaluationAgent().evaluate(state["candidate"], state["job"])
    except Exception as e:
        logger.error(
            "exp_node failed for %s: %s", state["candidate"].candidate_id[:8], e
        )
        output = {}
    return {"exp_output": output}


def tech_node(state: EvalState) -> dict:
    from agents.technical_agent import TechnicalEvaluationAgent

    try:
        output = TechnicalEvaluationAgent().evaluate(state["candidate"], state["job"])
    except Exception as e:
        logger.error(
            "tech_node failed for %s: %s", state["candidate"].candidate_id[:8], e
        )
        output = {}
    return {"tech_output": output}


def culture_node(state: EvalState) -> dict:
    from agents.culture_agent import CultureFitAgent

    try:
        output = CultureFitAgent().evaluate(state["candidate"], state["job"])
    except Exception as e:
        logger.error(
            "culture_node failed for %s: %s", state["candidate"].candidate_id[:8], e
        )
        output = {}
    return {"culture_output": output}


def judge_node(state: EvalState) -> dict:
    from agents.llm_judge import LLMJudgeAgent

    try:
        output = LLMJudgeAgent().evaluate(state["candidate"], state["job"])
    except Exception as e:
        logger.error(
            "judge_node failed for %s: %s", state["candidate"].candidate_id[:8], e
        )
        output = {}
    return {"judge_output": output}


def rank_node(state: EvalState) -> dict:
    """Assemble per-agent outputs into a CandidateScore and compute final weighted score."""
    candidate = state["candidate"]
    hit = state["hit"]
    cid = candidate.candidate_id

    score = CandidateScore(
        candidate_id=cid,
        retrieval_score=hit.get("rrf_score", 0.0),
        rerank_score=hit.get("rerank_score", 0.0),
        retrieved_chunks=hit.get("retrieved_chunks", []),
    )

    skill = state.get("skill_output") or {}
    score.skill_score = float(skill.get("skill_score", 0.0))
    score.missing_skills = skill.get("missing_skills", [])
    score.strengths.extend(skill.get("required_skills_matched", [])[:2])

    exp = state.get("exp_output") or {}
    score.experience_score = float(exp.get("experience_score", 0.0))
    if exp.get("career_progression"):
        score.strengths.append(exp["career_progression"])

    score.technical_score = float(
        (state.get("tech_output") or {}).get("technical_score", 0.0)
    )
    score.culture_score = float(
        (state.get("culture_output") or {}).get("culture_score", 0.0)
    )

    judge = state.get("judge_output") or {}
    score.judge_score = float(judge.get("judge_score", 0.0))
    score.strengths.extend(judge.get("key_strengths", []))
    score.weaknesses.extend(judge.get("key_weaknesses", []))

    score = compute_final_score(score)
    return {"score": score}


def recommendation_node(state: EvalState) -> dict:
    """Generate recommendation text — runs sequentially after rank_node."""
    from agents.recommendation_agent import RecommendationAgent

    candidate = state["candidate"]
    job = state["job"]
    score = state["score"]
    try:
        score = RecommendationAgent().generate(candidate, job, score)
    except Exception as e:
        logger.error(
            "recommendation_node failed for %s: %s",
            candidate.candidate_id[:8],
            e,
        )
    return {"score": score}


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def _build_graph() -> Any:
    g = StateGraph(EvalState)

    # Register all nodes
    g.add_node("route", route_node)
    g.add_node("skip", skip_node)
    g.add_node("skill", skill_node)
    g.add_node("exp", exp_node)
    g.add_node("tech", tech_node)
    g.add_node("culture", culture_node)
    g.add_node("judge", judge_node)
    g.add_node("rank", rank_node)
    g.add_node("recommendation", recommendation_node)

    # Entry → route (plain node that initialises output slots)
    g.add_edge(START, "route")

    # Conditional edge: _route_edge returns "skip" or list[Send] for fan-out.
    # The path_map must declare every possible string return value; Send
    # targets are registered implicitly via the node declarations above.
    g.add_conditional_edges("route", _route_edge, {"skip": "skip"})

    # Skip path ends immediately — skipped candidates are filtered in pipeline
    g.add_edge("skip", END)

    # All 5 agent nodes converge on rank (fan-in)
    g.add_edge("skill", "rank")
    g.add_edge("exp", "rank")
    g.add_edge("tech", "rank")
    g.add_edge("culture", "rank")
    g.add_edge("judge", "rank")

    g.add_edge("rank", "recommendation")
    g.add_edge("recommendation", END)

    return g.compile()


# Module-level compiled graph — built once, reused across all candidates.
evaluation_graph = _build_graph()

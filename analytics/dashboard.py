"""Analytics dashboard — Plotly chart helpers."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Optional

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

from models import Candidate, RankedCandidate
from utils import get_logger

if TYPE_CHECKING:
    from models import BiasAuditResult

logger = get_logger(__name__)


def get_top_skills(candidates: list[Candidate], top_n: int = 20) -> go.Figure:
    all_skills = [skill for c in candidates for skill in c.skills]
    counts = Counter(all_skills).most_common(top_n)
    if not counts:
        return go.Figure().update_layout(title="No skill data available")
    df = pd.DataFrame(counts, columns=["Skill", "Count"])
    fig = px.bar(df, x="Count", y="Skill", orientation="h",
                 title=f"Top {top_n} Candidate Skills",
                 color="Count", color_continuous_scale="Blues")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=500)
    return fig


def get_industry_distribution(candidates: list[Candidate]) -> go.Figure:
    industries = [c.industry or "Unknown" for c in candidates]
    counts = Counter(industries)
    return px.pie(
        values=list(counts.values()),
        names=list(counts.keys()),
        title="Candidate Industry Distribution",
    )


def get_experience_distribution(candidates: list[Candidate]) -> go.Figure:
    yoe = [c.years_of_experience for c in candidates if c.years_of_experience is not None and c.years_of_experience >= 0]
    if not yoe:
        return go.Figure().update_layout(title="Years of Experience Distribution (no data)")
    df = pd.DataFrame({"Years of Experience": yoe})
    fig = px.histogram(
        df, x="Years of Experience",
        title="Years of Experience Distribution",
        nbins=max(1, min(20, max(yoe))),
        labels={"Years of Experience": "Years"},
    )
    fig.update_layout(bargap=0.1)
    return fig


def get_score_breakdown(ranked: list[RankedCandidate]) -> go.Figure:
    if not ranked:
        return go.Figure().update_layout(title="No candidates to display")

    categories = ["Skill", "Experience", "Technical", "Culture", "Judge"]
    fig = go.Figure()
    for rc in ranked[:5]:
        s = rc.score
        values = [s.skill_score * 100, s.experience_score * 100, s.technical_score * 100,
                  s.culture_score * 100, s.judge_score * 100]
        fig.add_trace(go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill="toself",
            name=rc.candidate.name or rc.candidate.candidate_id[:8],
        ))
    fig.update_layout(
        polar={"radialaxis": {"visible": True, "range": [0, 100]}},
        title="Top Candidates — Score Breakdown",
        showlegend=True,
    )
    return fig


def get_candidate_score_comparison(ranked: list[RankedCandidate]) -> go.Figure:
    if not ranked:
        return go.Figure()

    names = [rc.candidate.name or rc.candidate.candidate_id[:8] for rc in ranked[:10]]
    dimensions = ["skill_score", "experience_score", "technical_score", "culture_score", "judge_score", "final_score"]
    labels = ["Skill", "Experience", "Technical", "Culture", "Judge", "Final"]
    colors = ["#3b82d4", "#7c5cd8", "#10b981", "#f59e0b", "#ef4444", "#1f2328"]

    fig = go.Figure()
    for dim, label, color in zip(dimensions, labels, colors):
        values = [getattr(rc.score, dim) * 100 for rc in ranked[:10]]
        fig.add_trace(go.Bar(name=label, x=names, y=values, marker_color=color))
    fig.update_layout(barmode="group", title="Candidate Score Comparison",
                      yaxis_title="Score (%)", xaxis_title="Candidate", height=450)
    return fig


def get_hiring_funnel(total: int, retrieved: int, shortlisted: int) -> go.Figure:
    fig = go.Figure(go.Funnel(
        y=["Total Candidates", "Retrieved (Hybrid Search)", "Shortlisted (AI Evaluation)"],
        x=[total, retrieved, shortlisted],
        textinfo="value+percent initial",
        marker={"color": ["#3b82d4", "#7c5cd8", "#10b981"]},
    ))
    fig.update_layout(title="Hiring Funnel")
    return fig


def get_skills_gap_analysis(ranked: list[RankedCandidate]) -> go.Figure:
    missing_all = [skill for rc in ranked for skill in rc.score.missing_skills]
    counts = Counter(missing_all).most_common(15)
    if not counts:
        return go.Figure().update_layout(title="No missing skill data")
    df = pd.DataFrame(counts, columns=["Skill", "Count"])
    return px.bar(df, x="Skill", y="Count",
                  title="Top Missing Skills Across Candidates",
                  color="Count", color_continuous_scale="Reds")


def get_eval_score_distribution(eval_metrics: dict) -> go.Figure:
    dist = eval_metrics.get("score_distribution", {})
    if not dist:
        return go.Figure().update_layout(title="No distribution data")
    colors = ["#10b981", "#3b82d4", "#f59e0b", "#f97316", "#ef4444"]
    fig = go.Figure(go.Bar(
        x=list(dist.keys()), y=list(dist.values()),
        marker_color=colors[:len(dist)],
        text=list(dist.values()), textposition="auto",
    ))
    fig.update_layout(title="Final Score Distribution", xaxis_title="Score Range",
                      yaxis_title="# Candidates", yaxis=dict(dtick=1), height=320)
    return fig


def get_eval_recommendation_breakdown(eval_metrics: dict) -> go.Figure:
    rec = eval_metrics.get("recommendation_counts", {})
    if not rec:
        return go.Figure().update_layout(title="No recommendation data")
    color_map = {"Strong Hire": "#10b981", "Hire": "#3b82d4", "Consider": "#f59e0b", "Do Not Hire": "#ef4444"}
    names = list(rec.keys())
    fig = px.pie(
        values=list(rec.values()), names=names,
        title="Recommendation Breakdown",
        color_discrete_sequence=[color_map.get(n, "#57606a") for n in names],
    )
    fig.update_traces(textinfo="label+value")
    return fig


def get_bias_severity_chart(bias_results: "list[BiasAuditResult]") -> go.Figure:
    if not bias_results:
        return go.Figure().update_layout(title="No bias audit data")

    severity_color = {"none": "#10b981", "low": "#3b82d4", "medium": "#f59e0b", "high": "#ef4444"}
    names = [r.candidate_name or r.candidate_id[:8] for r in bias_results]
    scores = [r.fairness_score for r in bias_results]

    fig = go.Figure(go.Bar(
        x=scores, y=names, orientation="h",
        marker_color=[severity_color.get(r.severity, "#57606a") for r in bias_results],
        text=[f"{s:.1f}" for s in scores], textposition="auto",
        customdata=[r.severity.capitalize() for r in bias_results],
        hovertemplate="<b>%{y}</b><br>Fairness score: %{x:.1f}/10<br>Severity: %{customdata}<extra></extra>",
    ))
    fig.update_layout(
        title="Fairness Scores by Candidate",
        xaxis=dict(title="Fairness Score (10 = fully fair)", range=[0, 10.5]),
        yaxis=dict(categoryorder="array", categoryarray=list(reversed(names))),
        height=max(240, 60 * len(bias_results)),
    )
    return fig


def get_bias_flag_summary(bias_results: "list[BiasAuditResult]") -> go.Figure:
    if not bias_results:
        return go.Figure().update_layout(title="No bias audit data")

    all_types: list[str] = []
    for r in bias_results:
        all_types.extend(r.bias_types)

    if not all_types:
        fig = go.Figure(go.Indicator(
            mode="number+delta",
            value=len(bias_results),
            title={"text": "Candidates Audited — No Bias Detected"},
            number={"suffix": " clean"},
            domain={"x": [0, 1], "y": [0, 1]},
        ))
        fig.update_layout(height=240)
        return fig

    counts = Counter(all_types).most_common()
    df = pd.DataFrame(counts, columns=["Bias Type", "Count"])
    fig = px.bar(df, x="Count", y="Bias Type", orientation="h",
                 title="Detected Bias Types", color="Count",
                 color_continuous_scale=["#fef9c3", "#f59e0b", "#ef4444"])
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=max(240, 50 * len(counts)))
    return fig

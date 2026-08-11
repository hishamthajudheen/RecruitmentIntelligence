"""
Evaluation Chart Helpers — Plotly figures for the DeepEval results page.
"""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go


# ---------------------------------------------------------------------------
# Metric overview charts
# ---------------------------------------------------------------------------

def get_metric_averages_bar(averages: dict[str, float], pass_rates: dict[str, float]) -> go.Figure:
    """
    Grouped bar chart: metric average scores alongside their pass rates.
    """
    if not averages:
        return go.Figure().update_layout(title="No metric data")

    names = list(averages.keys())
    avg_vals = [round(v * 100, 1) for v in averages.values()]
    pass_vals = [round(pass_rates.get(n, 0.0) * 100, 1) for n in names]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Avg Score (%)",
        x=names,
        y=avg_vals,
        marker_color="#3b82d4",
        text=[f"{v}%" for v in avg_vals],
        textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="Pass Rate (%)",
        x=names,
        y=pass_vals,
        marker_color="#10b981",
        text=[f"{v}%" for v in pass_vals],
        textposition="outside",
    ))
    fig.update_layout(
        barmode="group",
        title="DeepEval Metric Averages & Pass Rates",
        xaxis_title="Metric",
        yaxis_title="Score (%)",
        yaxis_range=[0, 110],
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def get_metric_radar(averages: dict[str, float]) -> go.Figure:
    """
    Radar / spider chart of average metric scores.
    """
    if not averages:
        return go.Figure().update_layout(title="No metric data")

    categories = list(averages.keys())
    values = [round(v * 100, 1) for v in averages.values()]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill="toself",
        name="Avg Score",
        marker_color="#3b82d4",
        fillcolor="rgba(59,130,212,0.2)",
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        title="Metric Score Radar",
        height=420,
    )
    return fig


# ---------------------------------------------------------------------------
# Per-candidate heatmap
# ---------------------------------------------------------------------------

def get_candidate_metric_heatmap(per_candidate: list[dict]) -> go.Figure:
    """
    Heatmap of metric scores — candidates on y-axis, metrics on x-axis.
    """
    if not per_candidate:
        return go.Figure().update_layout(title="No per-candidate data")

    # Collect all metric names
    all_metrics: list[str] = []
    for cand in per_candidate:
        for m in cand.get("metrics", {}):
            if m not in all_metrics:
                all_metrics.append(m)

    if not all_metrics:
        return go.Figure().update_layout(title="No metric data in per-candidate records")

    candidate_names = [c.get("name", f"C{i}") for i, c in enumerate(per_candidate)]
    z: list[list[float]] = []
    for cand in per_candidate:
        row = [
            round(cand.get("metrics", {}).get(m, {}).get("score", 0.0) * 100, 1)
            for m in all_metrics
        ]
        z.append(row)

    fig = go.Figure(go.Heatmap(
        z=z,
        x=all_metrics,
        y=candidate_names,
        colorscale="RdYlGn",
        zmin=0,
        zmax=100,
        text=[[f"{v:.0f}%" for v in row] for row in z],
        texttemplate="%{text}",
        hovertemplate="Candidate: %{y}<br>Metric: %{x}<br>Score: %{z:.1f}%<extra></extra>",
        colorbar=dict(title="Score (%)"),
    ))
    fig.update_layout(
        title="Per-Candidate Metric Scores",
        xaxis_title="DeepEval Metric",
        yaxis_title="Candidate",
        height=max(300, 80 + len(per_candidate) * 40),
    )
    return fig

"""Streamlit app — Recruitment Intelligence Platform."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import plotly.graph_objects as go

st.set_page_config(
    page_title="Recruitment Intelligence",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

from pipeline import RecruitmentPipeline
from models import RankedCandidate, Candidate
from analytics import dashboard as dash
from ui_logger import operation_status
from evaluation.metrics import compute_search_eval


@st.cache_resource(show_spinner="Initialising pipeline...")
def get_pipeline() -> RecruitmentPipeline:
    return RecruitmentPipeline()


def _init_state() -> None:
    defaults = {
        "ranked_results": [],
        "eval_metrics": {},
        "inferred_filters": {},
        "bias_results": [],
        "selected_candidate_id": None,
        "ingested": False,
        "last_jd": "",
        "_pending_ingest": None,
        "_target_page": None,
        "_ingest_result": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_sidebar(pipeline: RecruitmentPipeline) -> str:
    with st.sidebar:
        st.title("Recruitment Intelligence")
        st.divider()

        page = st.radio(
            "Navigation",
            ["Candidate Search", "Candidate Details", "Analytics Dashboard"],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("### Ingest Resumes")

        ingest_tab, upload_tab, paste_tab = st.tabs(["Batch (CSV/Dir)", "Single File", "Paste Text"])

        with ingest_tab:
            source_type = st.selectbox("Source type", ["csv", "directory"])
            placeholder = "./data/resumes.csv" if source_type == "csv" else "./data/resumes"
            source_path = st.text_input("Path", placeholder=placeholder, key="batch_path_input")

            if source_path.strip():
                p = Path(source_path.strip())
                if not p.exists():
                    st.caption("Path not found")
                elif source_type == "csv":
                    if p.is_file() and p.suffix.lower() == ".csv":
                        st.caption(f"CSV file — {p.stat().st_size / 1024:.1f} KB")
                    else:
                        st.caption("Not a .csv file")
                else:
                    exts = {".pdf", ".txt", ".docx", ".json", ".html"}
                    if p.is_dir():
                        files = [f for f in p.iterdir() if f.suffix.lower() in exts]
                        if files:
                            st.caption(f"{len(files)} resume file(s) found")
                            with st.expander("Preview", expanded=False):
                                for f in sorted(files)[:20]:
                                    st.markdown(f"<small>{f.name}</small>", unsafe_allow_html=True)
                                if len(files) > 20:
                                    st.markdown(f"<small>... and {len(files) - 20} more</small>", unsafe_allow_html=True)
                        else:
                            st.caption("No supported resume files found in this directory")
                    else:
                        st.caption("Not a directory")

            if st.button("Ingest", width='stretch'):
                if source_path.strip():
                    st.session_state._pending_ingest = {
                        "kind": "batch", "source_type": source_type, "source_path": source_path.strip(),
                    }
                    st.rerun()
                else:
                    st.warning("Please enter a path.")

        with upload_tab:
            uploaded = st.file_uploader("Upload resume", type=["pdf", "txt", "docx"])
            if uploaded and st.button("Parse & Add", width='stretch'):
                dest = Path("./resumes/uploads") / uploaded.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(uploaded.read())
                st.session_state._pending_ingest = {"kind": "file", "dest": str(dest), "filename": uploaded.name}
                st.rerun()

        with paste_tab:
            pasted = st.text_area("Resume text", height=200,
                                  placeholder="Paste the full resume text here...", key="sidebar_paste")
            if st.button("Parse & Add Text", width='stretch', key="btn_paste"):
                if pasted.strip():
                    st.session_state._pending_ingest = {"kind": "text", "text": pasted}
                    st.rerun()
                else:
                    st.warning("Please paste resume text first.")

        st.divider()
        st.metric("Candidates in system", pipeline.candidate_count)

    return page


def _run_pending_ingest(pipeline: RecruitmentPipeline) -> None:
    pending = st.session_state.get("_pending_ingest")
    if not pending:
        _render_ingest_result()
        return

    st.session_state._pending_ingest = None
    st.session_state._ingest_result = None
    kind = pending["kind"]

    if kind == "batch":
        source_type = pending["source_type"]
        source_path = pending["source_path"]
        try:
            with operation_status(f"Ingesting {source_type}: {source_path} ...") as log_panel:
                path = Path(source_path)
                if source_type == "csv":
                    count = pipeline.ingest_csv(path)
                    st.session_state.ingested = True
                    msg = f"Ingested {count} candidate(s) — total in system: {pipeline.candidate_count}"
                    log_panel.success(msg)
                    st.session_state._ingest_result = {"kind": "success", "msg": msg}
                else:
                    result = pipeline.ingest_directory(path)
                    st.session_state.ingested = True
                    parts = [f"{result['ingested']} candidate(s) ingested"]
                    if result["duplicates_dropped"]:
                        parts.append(f"{result['duplicates_dropped']} duplicate(s) dropped")
                    if result["failed"]:
                        parts.append(f"{len(result['failed'])} file(s) failed")
                    parts.append(f"Total in system: {result['total']}")
                    final_msg = " · ".join(parts)
                    if result["failed"]:
                        log_panel.warning(final_msg)
                        st.session_state._ingest_result = {
                            "kind": "warning",
                            "msg": final_msg + "\n\n**Failed files:** " + ", ".join(f"`{f}`" for f in result["failed"]),
                        }
                    else:
                        log_panel.success(final_msg)
                        st.session_state._ingest_result = {"kind": "success", "msg": final_msg}
        except Exception as e:
            msg = f"Ingestion failed: {e}"
            st.error(msg)
            st.session_state._ingest_result = {"kind": "error", "msg": msg}

    elif kind == "file":
        filename = pending["filename"]
        dest = Path(pending["dest"])
        try:
            with operation_status(f"Parsing {filename} ...") as log_panel:
                count = pipeline.ingest_file(dest)
                st.session_state.ingested = True
                msg = f"Added {count} candidate(s) from {filename} — total in system: {pipeline.candidate_count}"
                log_panel.success(msg)
                st.session_state._ingest_result = {"kind": "success", "msg": msg}
        except Exception as e:
            msg = f"Failed to parse {filename}: {e}"
            st.error(msg)
            st.session_state._ingest_result = {"kind": "error", "msg": msg}

    elif kind == "text":
        try:
            with operation_status("Parsing pasted resume text ...") as log_panel:
                count, candidate = pipeline.ingest_text(pending["text"])
                st.session_state.ingested = True
                skills_preview = "  —  Skills: " + ", ".join(candidate.skills[:8]) if candidate.skills else ""
                msg = f"Added: **{candidate.name or 'Unknown'}**{skills_preview} — total in system: {pipeline.candidate_count}"
                log_panel.success(msg)
                st.session_state._ingest_result = {"kind": "success", "msg": msg}
        except Exception as e:
            msg = f"Failed to parse resume text: {e}"
            st.error(msg)
            st.session_state._ingest_result = {"kind": "error", "msg": msg}

    _render_ingest_result()


def _render_ingest_result() -> None:
    result = st.session_state.get("_ingest_result")
    if not result:
        return
    {"success": st.success, "warning": st.warning, "error": st.error}[result["kind"]](result["msg"])


def page_candidate_search(pipeline: RecruitmentPipeline) -> None:
    st.title("Candidate Search")
    st.caption("Enter a job description to find the best-matched candidates.")

    if "jd_input" not in st.session_state:
        st.session_state["jd_input"] = st.session_state.last_jd

    st.text_area(
        "Job Description", height=200,
        placeholder="We are looking for a Senior Machine Learning Engineer with 5+ years of experience in Python, PyTorch, and MLOps...",
        key="jd_input",
    )
    jd = st.session_state["jd_input"]

    col1, col2, col3 = st.columns(3)
    top_k_retrieval = col1.number_input("Retrieval pool", min_value=5, max_value=100, value=20)
    top_k_eval = col2.number_input("Evaluate top", min_value=3, max_value=30, value=10)
    top_k_final = col3.number_input("Final shortlist", min_value=1, max_value=10, value=5)

    if st.button("Find Candidates", type="primary", width='stretch'):
        if not jd.strip():
            st.warning("Please enter a job description.")
            return
        if pipeline.candidate_count == 0:
            st.error("No candidates in system. Use the sidebar to ingest resumes first.")
            return

        st.session_state.last_jd = jd
        try:
            with operation_status("Running pipeline...") as log_panel:
                ranked, inferred_filters, bias_results = pipeline.match_candidates(
                    job_description=jd,
                    top_k_retrieval=int(top_k_retrieval),
                    top_k_eval=int(top_k_eval),
                    top_k_final=int(top_k_final),
                )
                st.session_state.ranked_results = ranked
                st.session_state.inferred_filters = inferred_filters
                st.session_state.bias_results = bias_results
                if pipeline.last_job:
                    st.session_state.eval_metrics = compute_search_eval(pipeline.last_job, ranked)
                log_panel.success(f"Done — {len(ranked)} candidates ranked.")
        except Exception as e:
            st.error(f"Pipeline error: {e}")
            return

    if st.session_state.ranked_results:
        _render_inferred_filters(st.session_state.inferred_filters)
        _render_eval_metrics(st.session_state.eval_metrics, st.session_state.last_jd, st.session_state.bias_results)
        _render_ranked_results(st.session_state.ranked_results)


def _render_inferred_filters(filters: dict) -> None:
    if not filters:
        return
    loc = filters.get("location")
    min_yoe = filters.get("min_years_of_experience")
    if not loc and min_yoe is None:
        return
    parts: list[str] = []
    if loc:
        parts.append(f"Location: **{loc.title()}**")
    if min_yoe is not None:
        parts.append(f"Min. experience: **{min_yoe}+ years**")
    st.info("Pre-filters applied from query: " + "  ·  ".join(parts))


def _render_eval_metrics(metrics: dict, last_jd: str, bias_results: list | None = None) -> None:
    if not metrics:
        return

    with st.expander("Search Quality Metrics", expanded=True):
        n = metrics.get("candidates_evaluated", 0)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Candidates Evaluated", n)
        c2.metric("Avg Final Score",    f"{metrics.get('avg_final_score', 0) * 100:.1f}%")
        c3.metric("Avg Skill Match",    f"{metrics.get('avg_skill_score', 0) * 100:.1f}%")
        c4.metric("Top-1 Skill Cover.", f"{metrics.get('top1_skill_coverage', 0) * 100:.1f}%")
        c5.metric("Avg Skill Cover.",   f"{metrics.get('avg_skill_coverage', 0) * 100:.1f}%")

        st.divider()

        st.markdown("##### Average sub-scores across all evaluated candidates")
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Experience", f"{metrics.get('avg_experience_score', 0) * 100:.1f}%")
        sc2.metric("Technical",  f"{metrics.get('avg_technical_score',  0) * 100:.1f}%")
        sc3.metric("Culture",    f"{metrics.get('avg_culture_score',    0) * 100:.1f}%")
        sc4.metric("Judge",      f"{metrics.get('avg_judge_score',      0) * 100:.1f}%")

        st.divider()

        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(dash.get_eval_score_distribution(metrics), width='stretch')
        with ch2:
            st.plotly_chart(dash.get_eval_recommendation_breakdown(metrics), width='stretch')

        if bias_results:
            st.divider()
            _render_bias_audit(bias_results)


def _render_bias_audit(bias_results: list) -> None:
    from models import BiasAuditResult

    st.markdown("##### 🔍 Fairness Audit")

    n = len(bias_results)
    flagged = [r for r in bias_results if r.bias_detected]
    avg_fairness = sum(r.fairness_score for r in bias_results) / n if n else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Candidates Audited", n)
    k2.metric("Flagged for Bias", len(flagged),
              delta=f"{len(flagged)} issue{'s' if len(flagged) != 1 else ''}" if flagged else None,
              delta_color="inverse")
    k3.metric("Avg Fairness Score", f"{avg_fairness:.1f} / 10")

    severity_counts = {}
    for r in bias_results:
        severity_counts[r.severity] = severity_counts.get(r.severity, 0) + 1
    worst = (
        "high" if severity_counts.get("high", 0) > 0 else
        "medium" if severity_counts.get("medium", 0) > 0 else
        "low" if severity_counts.get("low", 0) > 0 else
        "none"
    )
    k4.metric("Worst Severity", {"none": "✅ None", "low": "🟡 Low", "medium": "🟠 Medium", "high": "🔴 High"}.get(worst, worst))

    bc1, bc2 = st.columns(2)
    with bc1:
        st.plotly_chart(dash.get_bias_severity_chart(bias_results), width='stretch')
    with bc2:
        st.plotly_chart(dash.get_bias_flag_summary(bias_results), width='stretch')

    if flagged:
        st.markdown("**Flagged candidate details**")
        for r in flagged:
            sev_icon = {"low": "🟡", "medium": "🟠", "high": "🔴"}.get(r.severity, "⚪")
            with st.expander(
                f"{sev_icon} {r.candidate_name or r.candidate_id[:8]} — "
                f"Severity: {r.severity.capitalize()}  |  Fairness: {r.fairness_score:.1f}/10",
                expanded=False,
            ):
                if r.audit_summary:
                    st.info(r.audit_summary)
                if r.bias_types:
                    st.markdown(f"**Bias types detected:** {', '.join(r.bias_types)}")
                if r.flagged_statements:
                    st.markdown("**Flagged statements:**")
                    for stmt in r.flagged_statements:
                        st.warning(stmt)
                if r.recommendations:
                    st.markdown("**Recommendations:**")
                    for rec in r.recommendations:
                        st.markdown(f"- {rec}")
    else:
        st.success("No bias detected across any evaluated candidate.")


def _render_ranked_results(ranked: list[RankedCandidate]) -> None:
    st.divider()
    st.subheader(f"Top {len(ranked)} Candidates")
    st.plotly_chart(dash.get_candidate_score_comparison(ranked), width='stretch')

    for i, rc in enumerate(ranked, 1):
        rec_label = {
            "Strong Hire": "[Strong Hire]", "Hire": "[Hire]",
            "Consider": "[Consider]", "Do Not Hire": "[Do Not Hire]",
        }.get(rc.score.recommendation, "")

        with st.expander(
            f"{i}. {rc.candidate.name or 'Unknown'} — Score: {rc.score.final_score * 100:.1f}%  {rec_label}",
            expanded=(i == 1),
        ):
            col_l, col_r = st.columns([2, 1])
            with col_l:
                st.markdown(f"**Email:** {rc.candidate.email or 'N/A'}")
                yoe = rc.candidate.years_of_experience
                yoe_str = f"{yoe} yr{'s' if yoe != 1 else ''}" if yoe is not None else "unknown"
                st.markdown(
                    f"**Location:** {rc.candidate.location.title() if rc.candidate.location else 'N/A'} "
                    f"| **Industry:** {rc.candidate.industry or 'N/A'} "
                    f"| **Experience:** {yoe_str}"
                )
                if rc.candidate.skills:
                    st.markdown("**Skills:**")
                    st.write(" · ".join(rc.candidate.skills[:15]))
                if rc.score.summary:
                    st.markdown("**Summary:**")
                    st.info(rc.score.summary)
            with col_r:
                _render_score_gauge(rc)
                if st.button("View Full Profile", key=f"view_{rc.candidate.candidate_id}"):
                    st.session_state.selected_candidate_id = rc.candidate.candidate_id
                    st.session_state._target_page = "Candidate Details"
                    st.rerun()


def _render_score_gauge(rc: RankedCandidate) -> None:
    s = rc.score
    for label, val in [("Skill", s.skill_score), ("Experience", s.experience_score),
                        ("Technical", s.technical_score), ("Culture", s.culture_score), ("Judge", s.judge_score)]:
        st.metric(label, f"{val * 100:.0f}%")


def page_candidate_details(pipeline: RecruitmentPipeline) -> None:
    st.title("Candidate Details")

    candidates = pipeline.get_all_candidates()
    if not candidates:
        st.info("No candidates ingested yet. Use the sidebar to add resumes.")
        return

    id_map = {f"{c.name or c.candidate_id[:8]} ({c.email or c.candidate_id[:8]})": c.candidate_id for c in candidates}

    default_label = None
    if st.session_state.selected_candidate_id:
        for label, cid in id_map.items():
            if cid == st.session_state.selected_candidate_id:
                default_label = label
                break

    options = list(id_map.keys())
    selected_label = st.selectbox("Select Candidate", options, index=options.index(default_label) if default_label else 0)
    cid = id_map[selected_label]
    candidate = pipeline.get_candidate(cid)
    if not candidate:
        st.error("Candidate not found.")
        return

    score = next((rc.score for rc in st.session_state.ranked_results if rc.candidate.candidate_id == cid), None)

    st.subheader(candidate.name or "Unknown Candidate")
    yoe = candidate.years_of_experience
    yoe_caption = f"{yoe} yr{'s' if yoe != 1 else ''} exp" if yoe is not None else "exp: unknown"
    st.caption(
        f"ID: {cid} | Email: {candidate.email or 'N/A'} "
        f"| Location: {candidate.location.title() if candidate.location else 'N/A'} "
        f"| {yoe_caption}"
    )

    tab_profile, tab_scores, tab_resume = st.tabs(["Profile", "Scores", "Resume Text"])

    with tab_profile:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Skills")
            if candidate.skills:
                for skill in candidate.skills:
                    st.markdown(f"- {skill}")
            else:
                st.write("No skills extracted.")
            st.markdown("#### Education")
            for edu in candidate.education:
                st.markdown(f"- {edu}")
            st.markdown("#### Certifications")
            for cert in candidate.certifications:
                st.markdown(f"- {cert}")
        with col_b:
            st.markdown("#### Experience")
            for exp in candidate.experience:
                st.markdown(f"- {exp}")
            st.markdown("#### Projects")
            for proj in candidate.projects:
                st.markdown(f"- {proj}")

    with tab_scores:
        if score:
            col1, col2, col3 = st.columns(3)
            col1.metric("Final Score", f"{score.final_score * 100:.1f}%")
            col2.metric("Recommendation", score.recommendation)
            col3.metric("Skill Match", f"{score.skill_score * 100:.1f}%")

            st.divider()
            sub_col1, sub_col2 = st.columns(2)
            with sub_col1:
                st.markdown("#### Strengths")
                for s in score.strengths[:5]:
                    st.markdown(f"- {s}")
                st.markdown("#### Missing Skills")
                for ms in score.missing_skills[:5]:
                    st.markdown(f"- {ms}")
            with sub_col2:
                st.markdown("#### Weaknesses")
                for w in score.weaknesses[:3]:
                    st.markdown(f"- {w}")
                st.markdown("#### Recommendation")
                st.info(score.summary or "No summary generated.")

            st.plotly_chart(
                dash.get_score_breakdown([type("RC", (), {"candidate": candidate, "score": score})()]),
                width='stretch',
            )
        else:
            st.info("Run a candidate search first to see evaluation scores for this candidate.")

    with tab_resume:
        st.text_area("Full Resume Text", value=candidate.resume_text, height=400)


def page_analytics(pipeline: RecruitmentPipeline) -> None:
    st.title("Analytics Dashboard")

    candidates = pipeline.get_all_candidates()
    ranked = st.session_state.ranked_results

    if not candidates:
        st.info("No candidates available. Ingest resumes to see analytics.")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Candidates", len(candidates))
    col2.metric("Industries", len({c.industry for c in candidates if c.industry}))
    col3.metric("Locations", len({c.location for c in candidates if c.location}))
    col4.metric("Last Search Results", len(ranked))

    st.divider()

    col_l, col_r = st.columns(2)
    with col_l:
        st.plotly_chart(dash.get_top_skills(candidates, top_n=20), width='stretch')
    with col_r:
        st.plotly_chart(dash.get_industry_distribution(candidates), width='stretch')

    st.plotly_chart(dash.get_experience_distribution(candidates), width='stretch')

    if ranked:
        st.divider()
        st.subheader("Last Search Analysis")
        col_l2, col_r2 = st.columns(2)
        with col_l2:
            st.plotly_chart(dash.get_score_breakdown(ranked), width='stretch')
        with col_r2:
            st.plotly_chart(dash.get_skills_gap_analysis(ranked), width='stretch')
        st.plotly_chart(dash.get_hiring_funnel(len(candidates), 20, len(ranked)), width='stretch')


def main() -> None:
    _init_state()
    pipeline = get_pipeline()
    page = render_sidebar(pipeline)

    if st.session_state._target_page:
        page = st.session_state._target_page
        st.session_state._target_page = None

    _run_pending_ingest(pipeline)

    if page == "Candidate Search":
        page_candidate_search(pipeline)
    elif page == "Candidate Details":
        page_candidate_details(pipeline)
    elif page == "Analytics Dashboard":
        page_analytics(pipeline)


if __name__ == "__main__":
    main()

"""Pages 5, 6, 7: Job Matching Results, Skill Gap Analysis, and Explainable AI Analysis."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from modules.matching_engine import MatchingEngine
from ui.components import (
    build_component_bar_chart,
    build_gap_donut_chart,
    build_score_gauge,
    render_badge_list,
    render_empty_state,
    render_kpi_card,
    render_notice,
    render_page_header,
)
from ui.icons import lucide_icon
from ui.state import log_activity, navigate_to
from utils.helpers import build_json_report, build_markdown_report


def render_matching_results_page() -> None:
    """Render Page 5: Job Matching Results with deterministic scores vs AI narrative."""
    render_page_header(
        title="Job Matching Results",
        subtitle="Deterministic 4-pillar compatibility breakdown, matched vs. missing skills, and audit-ready exports.",
    )
    bundle = st.session_state.get("analysis_bundle")
    if not bundle:
        render_empty_state(
            title="No Matching Results Yet",
            description="Upload a resume and analyze a job description to compute your explainable compatibility breakdown.",
            icon_name="target",
        )
        if st.button("Go to Job Description Input", icon=":material/work_outline:", type="primary"):
            navigate_to("job_description")
        return

    sb = bundle.score_breakdown
    st.caption(
        f"Resume: `{bundle.resume.source_filename}` · Target: **{bundle.job.job_title}** · "
        f"Pipeline Latency: `{bundle.timings_ms.get('total_ms', 0):.0f} ms`"
    )

    # 4 Component KPI Cards
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        c = sb.components["skill"]
        render_kpi_card("Skills Compatibility", f"{c.raw_score:.0%}", f"{c.weighted_points:.1f} / {c.effective_weight*100:.0f} pts", "code", "lime")
    with k2:
        c = sb.components["experience"]
        render_kpi_card("Experience Match", f"{c.raw_score:.0%}", f"{c.weighted_points:.1f} / {c.effective_weight*100:.0f} pts", "briefcase", "lavender")
    with k3:
        c = sb.components["project"]
        render_kpi_card("Project Relevance", f"{c.raw_score:.0%}", f"{c.weighted_points:.1f} / {c.effective_weight*100:.0f} pts", "layers", "")
    with k4:
        c = sb.components["qualification"]
        sub = "Omitted by JD" if not c.applicable else f"{c.weighted_points:.1f} / {c.effective_weight*100:.0f} pts"
        render_kpi_card("Qualification Match", f"{c.raw_score:.0%}" if c.applicable else "N/A", sub, "graduation-cap", "lime")

    # Charts Row
    c_gauge, c_bars = st.columns([1.0, 1.4], gap="medium")
    with c_gauge:
        with st.container(border=True):
            st.markdown("**Overall Compatibility Score (Deterministic)**")
            st.plotly_chart(build_score_gauge(sb.overall_score, sb.alignment_band), width="stretch")
    with c_bars:
        with st.container(border=True):
            st.markdown("**Component Contribution Comparison**")
            st.plotly_chart(build_component_bar_chart(sb), width="stretch")

    render_notice("Methodology Guarantee:", sb.score_disclaimer)

    # Matched vs Missing & Relevant Experience Indicators
    m_col, exp_col = st.columns(2, gap="medium")
    with m_col:
        with st.container(border=True):
            st.markdown(
                f'<div class="resq-section-heading">{lucide_icon("check-circle", 17, "#3F6212")} Matched vs. Missing Skills</div>',
                unsafe_allow_html=True,
            )
            matched_names = [m.canonical_skill for m in sb.skill_matches if m.status in ("exact", "synonym", "semantic")]
            st.markdown("**Matched Skills**")
            st.markdown(render_badge_list(matched_names, "matched"), unsafe_allow_html=True)
            if sb.transferable_skills:
                st.markdown("<div style='margin-top:0.55rem'><strong>Transferable Bridges</strong></div>", unsafe_allow_html=True)
                st.markdown(render_badge_list(sb.transferable_skills, "transferable"), unsafe_allow_html=True)
            st.markdown("<div style='margin-top:0.55rem'><strong>Missing Required Skills</strong></div>", unsafe_allow_html=True)
            st.markdown(render_badge_list(sb.missing_required_skills, "missing"), unsafe_allow_html=True)

    with exp_col:
        with st.container(border=True):
            st.markdown(
                f'<div class="resq-section-heading">{lucide_icon("briefcase", 17, "#5B21B6")} Experience & Evidence Indicators</div>',
                unsafe_allow_html=True,
            )
            st.write(f"**Computed Summary:** {sb.components['experience'].summary}")
            for quote in sb.components["experience"].evidence_quotes[:3]:
                st.markdown(f"- *\"{quote}\"*")
            if not sb.components["experience"].evidence_quotes:
                st.caption("No experience bullets extracted.")

    # Clearly separate Computed Table from AI Explanatory Text
    with st.container(border=True):
        st.markdown("**1. Computed Component Breakdown (Deterministic Math)**")
        rows = [
            {
                "Component": sb.components[k].name,
                "Normalized Score": f"{sb.components[k].raw_score:.0%}",
                "Effective Weight": f"{sb.components[k].effective_weight:.0%}",
                "Weighted Points": f"{sb.components[k].weighted_points:.2f}",
                "Computation Summary": sb.components[k].summary,
            }
            for k in ("skill", "experience", "project", "qualification")
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with st.container(border=True):
        st.markdown(
            f"**2. Explanatory Narrative** · Generation: `{bundle.explanation_rag.generation_method}` "
            f"· Retrieval: `{bundle.explanation_rag.retrieval_method}`"
        )
        st.markdown(bundle.explanation_rag.answer)

    # Downloads
    d1, d2 = st.columns(2, gap="medium")
    with d1:
        if st.download_button(
            "Download Markdown Report (.md)",
            data=build_markdown_report(bundle),
            file_name=f"resq_report_{bundle.resume.resume_id}.md",
            mime="text/markdown",
            icon=":material/download:",
            width="stretch",
        ):
            log_activity("Report Exported", "Markdown audit report (.md)")
    with d2:
        if st.download_button(
            "Download Full JSON Report (.json)",
            data=build_json_report(bundle),
            file_name=f"resq_report_{bundle.resume.resume_id}.json",
            mime="application/json",
            icon=":material/data_object:",
            width="stretch",
        ):
            log_activity("Report Exported", "Structured JSON report (.json)")


def render_skill_gap_page() -> None:
    """Render Page 6: Interactive Skill Gap Analysis with badges, charts & project evidence."""
    render_page_header(
        title="Skill Gap Analysis",
        subtitle="Compare possessed skills against required and preferred job criteria with prioritized upskilling actions.",
    )
    bundle = st.session_state.get("analysis_bundle")
    if not bundle:
        render_empty_state(
            title="No Skill Gap Data Yet",
            description="Run a resume-to-job match first to see matched, partial, transferable, and missing skills.",
            icon_name="layers",
        )
        return

    gap = bundle.gap_report
    st.success(gap.coverage_summary)

    c1, c2 = st.columns([1.0, 1.35], gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("**Skill Coverage Distribution**")
            st.plotly_chart(build_gap_donut_chart(gap), width="stretch")

    with c2:
        with st.container(border=True):
            st.markdown(
                f'<div class="resq-section-heading">{lucide_icon("trending-up", 17, "#3F6212")} Prioritized Skills to Develop</div>',
                unsafe_allow_html=True,
            )
            if not gap.recommended_skills_to_learn:
                st.success("All required and preferred skills in this JD are evidenced!")
            for idx, g in enumerate(gap.recommended_skills_to_learn[:6], start=1):
                badge_cls = "missing" if g.priority == "high" else ("partial" if g.priority == "medium" else "lavender")
                st.markdown(
                    f"""
                    <div style="padding:0.45rem 0;border-bottom:1px solid #F3F4F6;">
                        <span class="resq-badge resq-badge-{badge_cls}">{html.escape(g.priority.upper())}</span>
                        <strong style="color:#111827;">{idx}. {html.escape(g.skill)}</strong>
                        <span style="font-size:0.76rem;color:#6B7280;">({html.escape(g.category)} · {html.escape(g.importance)})</span>
                        <div style="font-size:0.81rem;color:#4B5563;margin-top:0.18rem;">{html.escape(g.recommended_action)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Color-coded Skill Buckets
    with st.container(border=True):
        st.markdown("**Skill Buckets Overview**")
        b1, b2 = st.columns(2, gap="medium")
        with b1:
            st.markdown("**Possessed / Matched Skills**")
            st.markdown(render_badge_list([g.skill for g in gap.matched_skills], "matched"), unsafe_allow_html=True)
            st.markdown("<div style='margin-top:0.65rem'><strong>Needs Improvement (Partial / Transferable)</strong></div>", unsafe_allow_html=True)
            improve_names = [g.skill for g in gap.partial_skills] + [
                f"{g.matched_candidate_skill} -> {g.skill}" for g in gap.transferable_skills
            ]
            st.markdown(render_badge_list(improve_names, "transferable"), unsafe_allow_html=True)
        with b2:
            st.markdown("**Missing Required Skills**")
            st.markdown(render_badge_list([g.skill for g in gap.missing_skills if g.importance == "required"], "missing"), unsafe_allow_html=True)
            st.markdown("<div style='margin-top:0.65rem'><strong>Missing Preferred Skills</strong></div>", unsafe_allow_html=True)
            st.markdown(render_badge_list([g.skill for g in gap.missing_skills if g.importance == "preferred"], "partial"), unsafe_allow_html=True)

    # Filterable Detailed Comparison Table
    with st.container(border=True):
        st.markdown("**Detailed Skill-by-Skill Audit Table**")
        all_items = gap.matched_skills + gap.partial_skills + gap.transferable_skills + gap.missing_skills
        status_filter = st.multiselect(
            "Filter categories",
            options=["matched", "partial", "transferable", "missing"],
            default=["matched", "partial", "transferable", "missing"],
        )
        filtered = [i for i in all_items if i.category in status_filter]
        rows = [
            {
                "Skill": i.skill,
                "Importance": i.importance,
                "Status": i.category,
                "Priority": i.priority,
                "Candidate Evidence": i.matched_candidate_skill or (i.evidence_quote[:85] if i.evidence_quote else "—"),
                "Explanation": i.explanation,
            }
            for i in filtered
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # Relevant Project Evidence
    with st.container(border=True):
        st.markdown("**Relevant Project Evidence**")
        if gap.project_evidence:
            for pe in gap.project_evidence:
                with st.expander(f"{pe.project_name} · {len(pe.evidenced_job_skills)} target skill(s)", expanded=True):
                    st.markdown(render_badge_list(pe.evidenced_job_skills, "lime"), unsafe_allow_html=True)
                    st.caption(pe.snippet)
        else:
            st.caption("No project entries in the resume directly matched the target skills.")

    render_notice("Evidence Scope:", gap.disclaimer)


def render_explainable_ai_page(engine: MatchingEngine) -> None:
    """Render Page 7: Explainable AI (XAI) with matching evidence, missing quals & live Hybrid RAG Q&A."""
    render_page_header(
        title="Explainable AI Analysis",
        subtitle="Inspect exact chunk citations, positive matching factors, missing qualifications, and compare retrieval strategies.",
    )
    bundle = st.session_state.get("analysis_bundle")
    if not bundle:
        render_empty_state(
            title="No Explainable AI Report Yet",
            description="Run a resume-to-job match first to inspect Hybrid RAG citations and evidence verification.",
            icon_name="shield-check",
        )
        return

    rag = bundle.explanation_rag
    sb = bundle.score_breakdown
    gap = bundle.gap_report

    # Top telemetry bar
    t1, t2, t3, t4 = st.columns(4, gap="medium")
    with t1:
        render_kpi_card("Retrieval Mode", rag.retrieval_method.upper(), "BM25 + ChromaDB RRF", "search", "lime")
    with t2:
        render_kpi_card("Verified Citations", str(len(rag.verified_citation_ids)), f"IDs: {', '.join(rag.verified_citation_ids) or 'None'}", "check-circle", "lavender")
    with t3:
        render_kpi_card("Hallucinated Tags", str(len(rag.unverified_citation_ids)), "0 unverified citations" if not rag.unverified_citation_ids else "Warning: check tags", "shield-check", "")
    with t4:
        render_kpi_card("LLM Token Usage", str(bundle.llm_tokens_used), f"Est. ${bundle.llm_estimated_cost_usd:.6f}", "activity", "lime")

    # Positive Matching Factors vs Areas Requiring Improvement
    p_col, i_col = st.columns(2, gap="medium")
    with p_col:
        with st.container(border=True):
            st.markdown(
                f'<div class="resq-section-heading">{lucide_icon("check-circle", 17, "#3F6212")} Positive Matching Factors</div>',
                unsafe_allow_html=True,
            )
            st.markdown(f"- **Skill Alignment:** {sb.components['skill'].summary}")
            st.markdown(f"- **Relevant Experience:** {sb.components['experience'].summary}")
            st.markdown(f"- **Project Evidence:** {sb.components['project'].summary}")
            if gap.matched_skills:
                st.markdown("**Evidenced Strengths:** " + ", ".join(g.skill for g in gap.matched_skills[:6]))

    with i_col:
        with st.container(border=True):
            st.markdown(
                f'<div class="resq-section-heading">{lucide_icon("alert-circle", 17, "#B45309")} Missing Qualifications & Gaps</div>',
                unsafe_allow_html=True,
            )
            qual = sb.components["qualification"]
            st.markdown(f"- **Qualification Assessment:** {qual.summary}")
            if sb.missing_required_skills:
                st.markdown(f"- **Missing Required Skills:** {', '.join(sb.missing_required_skills)}")
            if sb.transferable_skills:
                st.markdown(f"- **Transferable Bridges Needed:** {', '.join(sb.transferable_skills)}")
            if not sb.missing_required_skills and not sb.transferable_skills:
                st.markdown("- No critical required skill gaps flagged.")

    # Grounded Narrative & Expandable Source Chunks
    with st.container(border=True):
        st.markdown("**Evidence-Grounded Explanation**")
        st.markdown(rag.answer)
        render_notice("Relevance vs. Confidence:", rag.score_disclaimer)

    st.markdown("**Retrieved Resume Source Evidence (`[E#]` Citations)**")
    for cite in rag.citations:
        with st.expander(
            f"[{cite.citation_id}] Section: {cite.section.upper()} · Relevance Score: {cite.retrieval_score:.4f} · Chunk: {cite.chunk_id}"
        ):
            st.code(cite.quote, language="text")

    # Interactive Hybrid RAG Query + 4-Method Comparison
    with st.container(border=True):
        st.markdown(
            f'<div class="resq-section-heading">{lucide_icon("search", 17, "#111827")} Interactive Evidence Query & Retrieval Comparison</div>',
            unsafe_allow_html=True,
        )
        user_q = st.text_input(
            "Ask a requirement-specific question about this resume",
            value="Does the candidate have RAG, NLP, or Docker project experience?",
        )
        if st.button("Retrieve Evidence & Compare Methods", icon=":material/manage_search:", type="primary"):
            mode = st.session_state.get("retrieval_mode", "hybrid")
            use_llm = bool(st.session_state.get("use_llm", False))
            with st.spinner("Running BM25 Keyword, ChromaDB Vector, and Hybrid RRF retrieval..."):
                qa_res = engine.rag_pipeline.query_evidence(
                    query=user_q,
                    resume_id=bundle.resume.resume_id,
                    mode=mode,
                    top_k=3,
                    use_llm=use_llm,
                )
                comp = engine.rag_pipeline.retriever.compare_methods(
                    query=user_q,
                    top_k=3,
                    resume_id=bundle.resume.resume_id,
                    include_reranker=(mode == "reranked"),
                )
                log_activity("Explainable AI Query", user_q[:55], category="rag")

            st.markdown(qa_res.answer)
            st.caption(
                f"Verified Citations: `{qa_res.verified_citation_ids}` · "
                f"Unverified: `{qa_res.unverified_citation_ids}`"
            )

            cols = st.columns(4 if mode == "reranked" else 3, gap="small")
            method_lists = [
                ("Keyword (BM25)", comp.bm25),
                ("Semantic (Vector)", comp.vector),
                ("Hybrid (RRF)", comp.hybrid),
            ]
            if mode == "reranked":
                method_lists.append(("Hybrid + Rerank", comp.reranked))

            for col, (m_title, hits) in zip(cols, method_lists):
                with col:
                    st.markdown(f"**{m_title}**")
                    if not hits:
                        st.caption("No matches found.")
                    for idx, h in enumerate(hits, start=1):
                        preview = h.text[:95].replace("\n", " ")
                        st.caption(f"#{idx} `{h.score:.4f}` · `{h.section}` — {preview}...")

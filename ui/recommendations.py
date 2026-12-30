"""Pages 8 & 9: Resume Improvement Suggestions and Job Role Recommendations."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from ui.components import (
    build_role_comparison_chart,
    render_badge_list,
    render_empty_state,
    render_notice,
    render_page_header,
)
from ui.icons import lucide_icon


def render_recommendations_page() -> None:
    """Render Page 8: Structured, zero-fabrication Resume Improvement Suggestions."""
    render_page_header(
        title="Resume Improvement",
        subtitle="Fact-preserving rewrites of existing work, clearly separated from future skills and portfolio projects.",
    )
    bundle = st.session_state.get("analysis_bundle")
    if not bundle:
        render_empty_state(
            title="No Recommendations Yet",
            description="Run a resume-to-job match first to generate grounded improvement suggestions.",
            icon_name="lightbulb",
        )
        return

    rec = bundle.recommendations
    resume = bundle.resume
    gap = bundle.gap_report

    render_notice("Zero-Fabrication Policy:", rec.integrity_notice)
    st.markdown(f"**Coaching Summary:** {rec.overall_coaching_note}")
    st.caption(f"Generation mode: `{rec.generation_method}`")
    for w in rec.warnings:
        st.warning(w)

    exp_rewrites = [rw for rw in rec.existing_experience_rewrites if rw.source_type == "experience"]
    proj_rewrites = [rw for rw in rec.existing_experience_rewrites if rw.source_type == "project"]

    tabs = st.tabs([
        "Experience & Projects",
        "Technical Skills & Projects to Build",
        "Summary, Keywords & Readability",
        "Learning Resources",
    ])

    # Tab 1: Experience & Project Description Improvements (Strictly Grounded in Existing Text)
    with tabs[0]:
        st.markdown(
            f'<div class="resq-section-heading">{lucide_icon("briefcase", 17, "#111827")} Experience Description Improvements (Existing Facts)</div>',
            unsafe_allow_html=True,
        )
        if not exp_rewrites:
            st.caption("No existing experience bullets detected to rewrite.")
        for rw in exp_rewrites:
            with st.container(border=True):
                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    st.markdown("**Original Resume Bullet**")
                    st.write(rw.original_text)
                with c2:
                    st.markdown("**Suggested Grounded Rewrite**")
                    st.write(rw.suggested_rewrite)
                st.caption(f"Rationale: {rw.why_better}")

        st.markdown(
            f'<div class="resq-section-heading" style="margin-top:0.8rem;">{lucide_icon("code", 17, "#5B21B6")} Project Description Improvements (Existing Facts)</div>',
            unsafe_allow_html=True,
        )
        if not proj_rewrites:
            st.caption("No separate project descriptions detected to rewrite.")
        for rw in proj_rewrites:
            with st.container(border=True):
                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    st.markdown("**Original Project Entry**")
                    st.write(rw.original_text)
                with c2:
                    st.markdown("**Suggested Grounded Rewrite**")
                    st.write(rw.suggested_rewrite)
                st.caption(f"Rationale: {rw.why_better}")

    # Tab 2: Technical Skill Improvements & Future Portfolio Projects
    with tabs[1]:
        st.markdown(
            f'<div class="resq-section-heading">{lucide_icon("sparkles", 17, "#3F6212")} New Skills & Portfolio Projects to Undertake (Future Steps)</div>',
            unsafe_allow_html=True,
        )
        if not rec.new_skills_or_projects_to_learn:
            st.success("No major technical skill gaps detected for this role.")
        for s in rec.new_skills_or_projects_to_learn:
            badge_cls = "missing" if s.priority == "high" else ("partial" if s.priority == "medium" else "lavender")
            with st.container(border=True):
                st.markdown(
                    f'<span class="resq-badge resq-badge-{badge_cls}">{html.escape(s.priority.upper())}</span> '
                    f'<strong>{html.escape(s.title)}</strong> '
                    f'<span style="color:#6B7280;font-size:0.8rem;">({html.escape(s.target_gap_skill)} · {html.escape(s.suggestion_type)})</span>',
                    unsafe_allow_html=True,
                )
                st.write(s.description)
                st.caption(s.resume_note)

    # Tab 3: Professional Summary, Keyword Optimization & Formatting/Readability (Content-Driven vs General)
    with tabs[2]:
        c_sum, c_fmt = st.columns(2, gap="medium")
        with c_sum:
            with st.container(border=True):
                st.markdown("**Professional Summary & Keyword Optimization (Based on Your Content)**")
                has_summary = bool(resume.sections.get("summary", "").strip())
                if has_summary:
                    st.write("- **Summary Present:** Align your opening 2 lines directly to *" + bundle.job.job_title + "* using only your verified core stack.")
                else:
                    st.write("- **Missing Summary Section:** Consider adding a concise 2–3 line Professional Summary highlighting your actual years of experience and strongest evidenced skills.")

                if gap.partial_skills:
                    partial_names = ", ".join(g.skill for g in gap.partial_skills)
                    st.write(f"- **Clarify Implicit Keywords:** Your resume implies `{partial_names}` semantically. Name the exact domain/tool explicitly wherever you genuinely used it.")
                if gap.transferable_skills:
                    trans_names = ", ".join(f"{g.matched_candidate_skill} -> {g.skill}" for g in gap.transferable_skills)
                    st.write(f"- **Transferable Positioning:** Highlight `{trans_names}` accurately without claiming direct production mastery until practiced.")
                if gap.missing_skills:
                    miss_names = ", ".join(g.skill for g in gap.missing_skills[:4])
                    st.write(f"- **Do NOT Stuff Missing Keywords:** `{miss_names}` were not found — learn and build proof before listing them.")

        with c_fmt:
            with st.container(border=True):
                st.markdown("**Formatting & Readability Guidance**")
                if resume.warnings:
                    st.markdown("*Document-Specific Parser Findings:*")
                    for w in resume.warnings:
                        st.markdown(f"- {w}")
                st.markdown("*General Readability Best Practices:*")
                st.markdown("- Keep standard single-column headings (`Summary`, `Skills`, `Experience`, `Projects`, `Education`) so ATS and parsers read every block cleanly.")
                st.markdown("- Export resumes as text-based PDF or DOCX (avoid image-only exports).")
                st.markdown("- Lead each bullet with a clear action verb and include verified outcomes where measured.")

    # Tab 4: Verified Learning Resources
    with tabs[3]:
        with st.container(border=True):
            st.markdown("**Verified Official Docs & Free Learning Resources**")
            if not rec.learning_resources:
                st.caption("No additional learning resources required for the current gaps.")
            for lr in rec.learning_resources:
                st.markdown(f"- **{lr.skill}:** [{lr.resource_title}]({lr.url}) — *{lr.provider}* (`{lr.cost_tier}`)")


def render_job_roles_page() -> None:
    """Render Page 9: Job Role Recommendations with chart, comparison table & View Details."""
    render_page_header(
        title="Job Role Recommendations",
        subtitle="Explore target roles ranked strictly by documented alignment with your extracted skills and transferable bridges.",
    )
    bundle = st.session_state.get("analysis_bundle")
    if not bundle:
        render_empty_state(
            title="No Role Recommendations Yet",
            description="Run a resume analysis first to compare your skills against ResQ's role catalog.",
            icon_name="compass",
        )
        return

    roles = bundle.recommendations.recommended_roles
    if not roles:
        st.warning("Role catalog not found (`data/processed/job_roles_catalog.json`).")
        return

    with st.container(border=True):
        st.markdown("**Role Alignment Ranking**")
        st.plotly_chart(build_role_comparison_chart(roles), width="stretch")

    # Visual Role Cards with Working "View Details" Expanders
    cols = st.columns(2, gap="medium")
    for idx, r in enumerate(roles):
        with cols[idx % 2]:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.5rem;margin-bottom:0.45rem;">
                        <div>
                            <div style="font-size:1.02rem;font-weight:700;color:#111827;">{html.escape(r.role_title)}</div>
                            <div style="font-size:0.78rem;color:#6B7280;">{html.escape(r.level)}</div>
                        </div>
                        <span class="resq-badge resq-badge-lime" style="font-size:0.82rem;">{r.alignment_score:.1f}% Match</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown("**Matched Skills**")
                st.markdown(render_badge_list(r.matched_skills, "matched"), unsafe_allow_html=True)

                if r.missing_skills:
                    st.markdown("<div style='margin-top:0.45rem'><strong>Missing Skills</strong></div>", unsafe_allow_html=True)
                    st.markdown(render_badge_list(r.missing_skills, "missing"), unsafe_allow_html=True)

                with st.expander("View Details"):
                    st.write(r.rationale)
                    if r.transferable_skills:
                        st.markdown("**Transferable Bridges:** " + ", ".join(r.transferable_skills))

    with st.container(border=True):
        st.markdown("**Role Comparison Matrix**")
        rows = [
            {
                "Role": r.role_title,
                "Level": r.level,
                "Alignment": f"{r.alignment_score:.1f}/100",
                "Matched Skills": ", ".join(r.matched_skills) or "—",
                "Transferable": ", ".join(r.transferable_skills) or "—",
                "Missing Skills": ", ".join(r.missing_skills) or "None",
            }
            for r in roles
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

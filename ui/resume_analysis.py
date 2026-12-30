"""Page 3: Structured Resume Analysis view (cards, skills, experience, projects, JSON)."""

from __future__ import annotations

import html

import streamlit as st

from ui.components import (
    render_badge_list,
    render_empty_state,
    render_kpi_card,
    render_page_header,
)
from ui.icons import lucide_icon
from ui.state import (
    detect_resume_soft_skills,
    navigate_to,
    split_tech_and_other_skills,
)


def render_resume_analysis_page() -> None:
    """Render Page 3: Resume Analysis with structured SaaS cards and JSON inspector."""
    render_page_header(
        title="Resume Analysis",
        subtitle="Structured breakdown of extracted skills, experience, projects, education, and certifications.",
    )

    resume = st.session_state.get("parsed_resume")
    if not resume:
        render_empty_state(
            title="No Resume Loaded",
            description="Upload a PDF, DOCX, or TXT resume first to inspect its structured sections and extracted skills.",
            icon_name="file-text",
        )
        if st.button("Go to Resume Upload", icon=":material/upload_file:", type="primary"):
            navigate_to("upload")
        return

    # KPI summary row
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card("Document Format", f"{resume.file_type.upper()}", f"{resume.page_count} page(s) · {resume.source_filename}", "file-text", "lime")
    with k2:
        render_kpi_card("Extracted Skills", str(len(resume.skills)), "Taxonomy & section scan", "code", "lavender")
    with k3:
        render_kpi_card("Merged Experience", f"{resume.total_experience_years:.1f} yrs", f"{len(resume.experience)} position(s)", "briefcase", "")
    with k4:
        render_kpi_card("Projects & Certs", f"{len(resume.projects)} / {len(resume.certifications)}", "Projects / Certifications", "award", "lime")

    for w in resume.warnings:
        st.warning(w)

    tabs = st.tabs(["Overview & Skills", "Work Experience", "Projects", "Education & Certs", "Structured JSON"])

    with tabs[0]:
        c_left, c_right = st.columns([1.05, 1.25], gap="medium")
        with c_left:
            with st.container(border=True):
                st.markdown(
                    f'<div class="resq-section-heading">{lucide_icon("file-text", 17, "#111827")} Profile & Summary</div>',
                    unsafe_allow_html=True,
                )
                st.caption(f"Resume ID: `{resume.resume_id}` · Source: `{resume.source_filename}`")
                summary_text = resume.sections.get("summary", "").strip()
                if summary_text:
                    st.write(summary_text)
                else:
                    st.caption("No explicit Professional Summary section found in this document.")

                header_text = resume.sections.get("header", "").strip()
                if header_text:
                    with st.expander("Header Block (Privacy-Preserved)"):
                        st.text(header_text)

        with c_right:
            tech_skills, _ = split_tech_and_other_skills(resume.skills)
            soft_skills = detect_resume_soft_skills(resume.cleaned_text)
            with st.container(border=True):
                st.markdown(
                    f'<div class="resq-section-heading">{lucide_icon("code", 17, "#3F6212")} Technical Skills ({len(tech_skills)})</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(render_badge_list(tech_skills, "lime"), unsafe_allow_html=True)

                st.markdown(
                    f'<div class="resq-section-heading" style="margin-top:1rem;">{lucide_icon("sparkles", 17, "#5B21B6")} Evidenced Soft Skills ({len(soft_skills)})</div>',
                    unsafe_allow_html=True,
                )
                if soft_skills:
                    st.markdown(render_badge_list(soft_skills, "lavender"), unsafe_allow_html=True)
                else:
                    st.caption("No explicit soft-skill phrases detected in the resume text.")

    with tabs[1]:
        if not resume.experience:
            st.info("No work experience entries detected in this resume.")
        for exp in resume.experience:
            with st.container(border=True):
                role_label = html.escape(exp.role or "Role Unspecified")
                org_label = html.escape(exp.organization or "Organization Unspecified")
                dur_label = html.escape(exp.duration or "Dates N/A")
                st.markdown(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.4rem;">
                        <div>
                            <span style="font-size:1rem;font-weight:700;color:#111827;">{role_label}</span>
                            <span style="font-size:0.9rem;color:#6B7280;"> · {org_label}</span>
                        </div>
                        <span class="resq-badge resq-badge-neutral">{dur_label} · {exp.years_estimate:.1f} yr(s)</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                for b in exp.bullets:
                    st.markdown(f"- {b}")

    with tabs[2]:
        if not resume.projects:
            st.info("No dedicated project entries detected in this resume.")
        for proj in resume.projects:
            with st.container(border=True):
                st.markdown(f"**{proj.name or 'Project'}**")
                st.write(proj.description or proj.raw_text)
                if proj.technologies:
                    st.markdown(render_badge_list(proj.technologies, "lavender"), unsafe_allow_html=True)

    with tabs[3]:
        e_col, c_col = st.columns(2, gap="medium")
        with e_col:
            with st.container(border=True):
                st.markdown(
                    f'<div class="resq-section-heading">{lucide_icon("graduation-cap", 17, "#111827")} Education</div>',
                    unsafe_allow_html=True,
                )
                if not resume.education:
                    st.caption("No formal education entries detected.")
                for edu in resume.education:
                    st.markdown(f"**{edu.degree or 'Degree'}**")
                    st.caption(f"{edu.institution or 'Institution N/A'} · {edu.duration or 'Dates N/A'}")
        with c_col:
            with st.container(border=True):
                st.markdown(
                    f'<div class="resq-section-heading">{lucide_icon("award", 17, "#3F6212")} Certifications</div>',
                    unsafe_allow_html=True,
                )
                if not resume.certifications:
                    st.caption("No certifications detected.")
                for cert in resume.certifications:
                    st.markdown(f"- {cert}")

    with tabs[4]:
        with st.container(border=True):
            st.markdown("**Validated Pydantic `ParsedResume` JSON**")
            st.json(resume.model_dump())

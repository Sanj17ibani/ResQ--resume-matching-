"""Dashboard (8 real backend cards), Resume Upload, and Job Description pages."""

from __future__ import annotations

import html
import json
from typing import Literal

import streamlit as st

from config.settings import PROJECT_ROOT, get_settings
from modules.matching_engine import MatchingEngine
from ui.components import (
    build_skill_gap_hbar,
    circular_progress_svg,
    render_badge_list,
    render_empty_state,
    render_notice,
    render_page_header,
)
from ui.icons import lucide_icon
from ui.state import (
    detect_resume_soft_skills,
    log_activity,
    navigate_to,
    record_matching_run,
    sha256_bytes,
    split_tech_and_other_skills,
)
from utils.validator import ResumeParseError


def _load_sample_eval_pairs() -> list[dict]:
    path = PROJECT_ROOT / "data" / "evaluation" / "eval_pairs.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def run_analysis_with_progress(
    engine: MatchingEngine,
    retrieval_mode: Literal["bm25", "vector", "hybrid", "reranked"],
    use_llm: bool,
) -> bool:
    """Execute the full MatchingEngine pipeline with a clean progress bar."""
    resume = st.session_state.get("parsed_resume")
    job = st.session_state.get("parsed_job")
    if not resume or not job:
        st.error("Please load both a Resume and a Job Description first.")
        return False

    bar = st.progress(0.0, text="Initializing ResQ Hybrid RAG pipeline...")
    try:
        bundle = engine.run_full_analysis(
            resume=resume,
            job=job,
            retrieval_mode=retrieval_mode,
            use_llm=use_llm,
            progress_cb=lambda msg, pct: bar.progress(pct, text=msg),
        )
        st.session_state["analysis_bundle"] = bundle
        record_matching_run(
            resume_name=resume.source_filename,
            job_title=job.job_title,
            score=bundle.score_breakdown.overall_score,
            mode=retrieval_mode,
        )
        log_activity(
            "Match Analysis Completed",
            f"{job.job_title} · {bundle.score_breakdown.overall_score:.1f}/100 ({retrieval_mode.upper()})",
            category="match",
        )
        bar.empty()
        return True
    except Exception as exc:
        bar.empty()
        st.error(f"Pipeline error: {exc}")
        return False


def render_home_dashboard(engine: MatchingEngine) -> None:
    """Render the 8-card Career Intelligence Dashboard powered strictly by real backend state."""
    render_page_header(
        eyebrow="Welcome back!",
        title="Your Career Intelligence Dashboard",
        subtitle="Track your resume performance and discover better career opportunities.",
    )

    resume = st.session_state.get("parsed_resume")
    job = st.session_state.get("parsed_job")
    bundle = st.session_state.get("analysis_bundle")

    # Beautiful Empty State when no resume is uploaded yet
    if resume is None:
        render_empty_state(
            title="Upload your resume to unlock Career Intelligence",
            description=(
                "ResQ parses PDF, DOCX, and TXT resumes locally, runs Hybrid RAG "
                "(BM25 + ChromaDB) against target job descriptions, and generates "
                "explainable, evidence-backed compatibility insights."
            ),
            icon_name="upload-cloud",
        )
        c_cta1, c_cta2 = st.columns([1.2, 1.8], gap="medium")
        with c_cta1:
            if st.button("Upload My Resume", icon=":material/upload_file:", type="primary", width="stretch"):
                navigate_to("upload")
        with c_cta2:
            pairs = _load_sample_eval_pairs()
            if pairs:
                with st.container(border=True):
                    st.markdown("**Explore with a Synthetic Sample (Zero PII)**")
                    labels = [f"{p['pair_id']}: {p['label_quality']}" for p in pairs]
                    chosen_idx = st.selectbox(
                        "Demo scenario",
                        range(len(pairs)),
                        format_func=lambda i: labels[i],
                        label_visibility="collapsed",
                    )
                    if st.button("Load Sample & Run Full Analysis", icon=":material/play_arrow:", width="stretch"):
                        pair = pairs[chosen_idx]
                        raw_bytes = pair["resume_text"].encode("utf-8")
                        parsed_res = engine.parse_resume(raw_bytes, filename=f"{pair['pair_id']}_sample.txt")
                        parsed_job = engine.analyze_job(pair["job_text"], use_llm=False)
                        st.session_state["parsed_resume"] = parsed_res
                        st.session_state["last_resume_sha256"] = sha256_bytes(raw_bytes)
                        st.session_state["parsed_job"] = parsed_job
                        st.session_state["jd_raw_text"] = pair["job_text"]
                        log_activity("Sample Resume Loaded", f"{parsed_res.source_filename} ({len(parsed_res.skills)} skills)")
                        log_activity("Job Description Analyzed", parsed_job.job_title)
                        run_analysis_with_progress(
                            engine=engine,
                            retrieval_mode=st.session_state.get("retrieval_mode", "hybrid"),
                            use_llm=st.session_state.get("use_llm", False),
                        )
                        st.rerun()

        render_notice(
            "Responsible AI:",
            "ResQ never invents candidate qualifications or activity. All dashboard metrics populate strictly from your parsed resume and matching runs.",
        )
        return

    # -------------------------------------------------------------------------
    # ROW 1 (Cards 1, 2, 3): Resume Status | Overall Match Score | Skills Overview
    # -------------------------------------------------------------------------
    col1, col2, col3 = st.columns([1.05, 1.1, 1.15], gap="medium")

    # Card 1: Resume Status
    with col1:
        last_date = st.session_state.get("last_analyzed_at") or "Not yet matched"
        file_sha = st.session_state.get("last_resume_sha256")
        sha_short = f"{file_sha[:10]}..." if file_sha else resume.resume_id
        st.markdown(
            f"""
            <div class="resq-card" style="height:100%;">
                <div class="resq-card-header">
                    <span class="resq-card-title">Resume Status</span>
                    <span class="resq-icon-box lime">{lucide_icon("file-text", 17, "#3F6212")}</span>
                </div>
                <div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.45rem;">
                    <span class="resq-badge resq-badge-matched">Parsed & Ready</span>
                    <span class="resq-badge resq-badge-neutral">{html.escape(resume.file_type.upper())}</span>
                </div>
                <div style="font-size:0.95rem;font-weight:700;color:#111827;word-break:break-word;margin-bottom:0.45rem;">
                    {html.escape(resume.source_filename)}
                </div>
                <div style="font-size:0.79rem;color:#6B7280;line-height:1.6;">
                    <div><strong>Skills Extracted:</strong> {len(resume.skills)}</div>
                    <div><strong>Last Analyzed:</strong> {html.escape(last_date)}</div>
                    <div><strong>SHA-256:</strong> <code>{html.escape(sha_short)}</code></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Card 2: Overall Match Score (Dark charcoal feature card with lime circular ring!)
    with col2:
        if bundle:
            sb = bundle.score_breakdown
            ring = circular_progress_svg(sb.overall_score, size=104, stroke=9, dark=True)
            st.markdown(
                f"""
                <div class="resq-card resq-card-dark" style="height:100%;">
                    <div class="resq-card-header">
                        <span class="resq-card-title">Overall Match Score</span>
                        <span class="resq-icon-box dark">{lucide_icon("target", 17, "#B7F34D")}</span>
                    </div>
                    <div class="resq-ring-wrap">
                        {ring}
                        <div style="min-width:0;">
                            <div style="font-size:0.86rem;font-weight:700;color:#B7F34D;margin-bottom:0.2rem;">
                                {html.escape(sb.alignment_band)}
                            </div>
                            <div style="font-size:0.77rem;color:#D1D5DB;line-height:1.35;">
                                Target: {html.escape(bundle.job.job_title)}
                            </div>
                            <div style="font-size:0.7rem;color:#9CA3AF;margin-top:0.35rem;">
                                Documented alignment (not hiring probability)
                            </div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            ring = circular_progress_svg(0, size=96, stroke=8, dark=True)
            st.markdown(
                f"""
                <div class="resq-card resq-card-dark" style="height:100%;">
                    <div class="resq-card-header">
                        <span class="resq-card-title">Overall Match Score</span>
                        <span class="resq-icon-box dark">{lucide_icon("target", 17, "#B7F34D")}</span>
                    </div>
                    <div class="resq-ring-wrap">
                        {ring}
                        <div>
                            <div style="font-size:0.88rem;font-weight:700;color:#FFFFFF;">Awaiting Job Match</div>
                            <div style="font-size:0.76rem;color:#9CA3AF;margin-top:0.2rem;">
                                Add a Job Description and run matching to compute your explainable score.
                            </div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Card 3: Skills Overview
    with col3:
        if bundle:
            gap = bundle.gap_report
            matched_n = len(gap.matched_skills) + len(gap.transferable_skills)
            missing_n = len(gap.missing_skills)
            pref_n = len(bundle.job.preferred_skills)
            st.markdown(
                f"""
                <div class="resq-card" style="height:100%;">
                    <div class="resq-card-header">
                        <span class="resq-card-title">Skills Overview</span>
                        <span class="resq-icon-box lavender">{lucide_icon("layers", 17, "#5B21B6")}</span>
                    </div>
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.55rem;">
                        <div style="background:#F9FAFB;border-radius:10px;padding:0.55rem 0.7rem;">
                            <div style="font-size:0.71rem;color:#6B7280;font-weight:600;">Extracted</div>
                            <div style="font-size:1.25rem;font-weight:800;color:#111827;">{len(resume.skills)}</div>
                        </div>
                        <div style="background:#F0FCE0;border-radius:10px;padding:0.55rem 0.7rem;">
                            <div style="font-size:0.71rem;color:#3F6212;font-weight:600;">Matched / Bridge</div>
                            <div style="font-size:1.25rem;font-weight:800;color:#3F6212;">{matched_n}</div>
                        </div>
                        <div style="background:#FEE2E2;border-radius:10px;padding:0.55rem 0.7rem;">
                            <div style="font-size:0.71rem;color:#B91C1C;font-weight:600;">Missing</div>
                            <div style="font-size:1.25rem;font-weight:800;color:#B91C1C;">{missing_n}</div>
                        </div>
                        <div style="background:#F3F0FF;border-radius:10px;padding:0.55rem 0.7rem;">
                            <div style="font-size:0.71rem;color:#5B21B6;font-weight:600;">JD Preferred</div>
                            <div style="font-size:1.25rem;font-weight:800;color:#5B21B6;">{pref_n}</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="resq-card" style="height:100%;">
                    <div class="resq-card-header">
                        <span class="resq-card-title">Skills Overview</span>
                        <span class="resq-icon-box lavender">{lucide_icon("layers", 17, "#5B21B6")}</span>
                    </div>
                    <div class="resq-kpi-value">{len(resume.skills)}</div>
                    <div class="resq-kpi-sub" style="margin-bottom:0.55rem;">Total skills extracted from resume</div>
                    <div>{render_badge_list(resume.skills[:6], "neutral")}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # -------------------------------------------------------------------------
    # ROW 2 (Cards 4, 5, 6): Experience & Qualification | Job Compatibility | Resume Improvement
    # -------------------------------------------------------------------------
    col4, col5, col6 = st.columns([1.1, 1.05, 1.05], gap="medium")

    # Card 4: Experience and Qualification
    with col4:
        edu_text = (
            f"{resume.education[0].degree} ({resume.education[0].institution or 'Institution listed'})"
            if resume.education
            else "No formal education parsed"
        )
        tech_skills, _ = split_tech_and_other_skills(resume.skills)
        soft_skills = detect_resume_soft_skills(resume.cleaned_text)
        st.markdown(
            f"""
            <div class="resq-card" style="height:100%;">
                <div class="resq-card-header">
                    <span class="resq-card-title">Experience & Qualification</span>
                    <span class="resq-icon-box">{lucide_icon("graduation-cap", 17, "#111827")}</span>
                </div>
                <div style="font-size:0.83rem;color:#374151;line-height:1.5;">
                    <div><strong>Experience:</strong> {resume.total_experience_years:.1f} yr(s) across {len(resume.experience)} role(s)</div>
                    <div style="margin-top:0.25rem;"><strong>Education:</strong> {html.escape(edu_text)}</div>
                    <div style="margin-top:0.45rem;"><strong>Technical:</strong><br>{render_badge_list(tech_skills[:5], "lime")}</div>
                    <div style="margin-top:0.35rem;"><strong>Competencies:</strong><br>{render_badge_list(soft_skills[:4], "lavender")}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Card 5: Job Compatibility
    with col5:
        if bundle and bundle.recommendations.recommended_roles:
            roles_html = ""
            for role in bundle.recommendations.recommended_roles[:4]:
                bar_w = max(4, min(100, int(role.alignment_score)))
                roles_html += f"""
                <div style="margin-bottom:0.55rem;">
                    <div style="display:flex;justify-content:space-between;font-size:0.8rem;font-weight:600;color:#111827;">
                        <span>{html.escape(role.role_title)}</span>
                        <span>{role.alignment_score:.0f}%</span>
                    </div>
                    <div style="background:#F3F4F6;height:6px;border-radius:999px;margin-top:0.2rem;overflow:hidden;">
                        <div style="background:#84CC16;width:{bar_w}%;height:100%;border-radius:999px;"></div>
                    </div>
                </div>
                """
            st.markdown(
                f"""
                <div class="resq-card" style="height:100%;">
                    <div class="resq-card-header">
                        <span class="resq-card-title">Job Compatibility</span>
                        <span class="resq-icon-box lime">{lucide_icon("briefcase", 17, "#3F6212")}</span>
                    </div>
                    {roles_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="resq-card" style="height:100%;">
                    <div class="resq-card-header">
                        <span class="resq-card-title">Job Compatibility</span>
                        <span class="resq-icon-box lime">{lucide_icon("briefcase", 17, "#3F6212")}</span>
                    </div>
                    <div style="font-size:0.84rem;color:#6B7280;line-height:1.5;">
                        Run a Job Match to compare your profile against compatible target roles in ResQ's catalog.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Card 6: Resume Improvement
    with col6:
        if bundle:
            rec = bundle.recommendations
            total_sugg = len(rec.existing_experience_rewrites) + len(rec.new_skills_or_projects_to_learn)
            previews = []
            for rw in rec.existing_experience_rewrites[:1]:
                previews.append(f"Rewrite: {rw.suggested_rewrite[:85]}...")
            for ns in rec.new_skills_or_projects_to_learn[:2]:
                previews.append(f"[{ns.priority.upper()}] {ns.title}")
            preview_html = "".join(
                f'<div style="font-size:0.78rem;color:#4B5563;padding:0.28rem 0;border-bottom:1px solid #F3F4F6;">{html.escape(p)}</div>'
                for p in previews
            ) or '<div style="font-size:0.8rem;color:#6B7280;">No major improvements flagged.</div>'
            st.markdown(
                f"""
                <div class="resq-card" style="height:100%;">
                    <div class="resq-card-header">
                        <span class="resq-card-title">Resume Improvement</span>
                        <span class="resq-icon-box lavender">{lucide_icon("sparkles", 17, "#5B21B6")}</span>
                    </div>
                    <div class="resq-kpi-value">{total_sugg}</div>
                    <div class="resq-kpi-sub" style="margin-bottom:0.45rem;">Actionable grounded suggestions</div>
                    {preview_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="resq-card" style="height:100%;">
                    <div class="resq-card-header">
                        <span class="resq-card-title">Resume Improvement</span>
                        <span class="resq-icon-box lavender">{lucide_icon("sparkles", 17, "#5B21B6")}</span>
                    </div>
                    <div style="font-size:0.84rem;color:#6B7280;line-height:1.5;">
                        Complete a Job Match to receive fact-preserving bullet rewrites and gap-closing project plans.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # -------------------------------------------------------------------------
    # ROW 3 (Cards 7 & 8): Skill Gap Overview Chart | Recent Activity
    # -------------------------------------------------------------------------
    col7, col8 = st.columns([1.25, 1.0], gap="medium")

    with col7:
        with st.container(border=True):
            st.markdown(
                f'<div class="resq-section-heading">{lucide_icon("trending-up", 17, "#111827")} Skill Gap Overview</div>',
                unsafe_allow_html=True,
            )
            if bundle:
                st.plotly_chart(build_skill_gap_hbar(bundle.gap_report), width="stretch")
                st.caption(bundle.gap_report.coverage_summary)
            else:
                st.caption("Run a job match to visualize matched vs. missing skills.")
                if st.button("Go to Job Description Input", icon=":material/work_outline:", type="primary"):
                    navigate_to("job_description")

    with col8:
        with st.container(border=True):
            st.markdown(
                f'<div class="resq-section-heading">{lucide_icon("activity", 17, "#111827")} Recent Activity</div>',
                unsafe_allow_html=True,
            )
            logs = st.session_state.get("activity_log", [])
            if not logs:
                st.caption("No activity recorded yet.")
            else:
                items_html = "".join(
                    f"""
                    <div class="resq-activity-item">
                        <span class="resq-activity-dot"></span>
                        <div>
                            <div class="resq-activity-title">{html.escape(entry['action'])}</div>
                            <div class="resq-activity-meta">{html.escape(entry['detail'])} · {html.escape(entry['timestamp'])}</div>
                        </div>
                    </div>
                    """
                    for entry in logs[:5]
                )
                st.markdown(items_html, unsafe_allow_html=True)

    render_notice(
        "Responsible AI:",
        bundle.score_breakdown.score_disclaimer
        if bundle
        else "ResQ evaluates documented textual alignment using verifiable resume evidence. It never fabricates qualifications.",
    )


def render_resume_upload_page(engine: MatchingEngine) -> None:
    """Render Page 2: Resume Upload with validation, preview, replace/remove & 'Analyze My Resume'."""
    render_page_header(
        title="Resume Upload",
        subtitle="Upload a text-based PDF, DOCX, or TXT resume for structured extraction and Hybrid RAG indexing.",
    )
    settings = get_settings()

    left, right = st.columns([1.35, 1.0], gap="large")

    with left:
        with st.container(border=True):
            st.markdown(
                f'<div class="resq-section-heading">{lucide_icon("upload-cloud", 18, "#3F6212")} Upload Document</div>',
                unsafe_allow_html=True,
            )
            st.caption(
                f"Supported formats: **PDF, DOCX, TXT** · Max size: **{settings.max_upload_size_mb} MB** · "
                "Automatic magic-byte validation & scanned PDF detection."
            )

            uploaded = st.file_uploader(
                "Drag and drop your resume here or click Browse files",
                type=["pdf", "docx", "txt"],
                help="Use anonymized resumes when testing with Gemini Free Tier keys.",
            )

            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                size_kb = len(raw_bytes) / 1024
                st.markdown(
                    f"""
                    <div style="background:#F9FAFB;border:1px solid #E5E7EB;border-radius:10px;padding:0.75rem 0.9rem;margin:0.65rem 0;">
                        <div style="font-size:0.86rem;font-weight:600;color:#111827;">{html.escape(uploaded.name)}</div>
                        <div style="font-size:0.76rem;color:#6B7280;margin-top:0.15rem;">
                            Size: {size_kb:.1f} KB · SHA-256: <code>{sha256_bytes(raw_bytes)[:14]}...</code>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("Analyze My Resume", icon=":material/document_scanner:", type="primary", width="stretch"):
                    with st.spinner("Extracting text, sections, skills, experience, and projects..."):
                        try:
                            parsed = engine.parse_resume(raw_bytes, filename=uploaded.name)
                            st.session_state["parsed_resume"] = parsed
                            st.session_state["last_resume_sha256"] = sha256_bytes(raw_bytes)
                            st.session_state.pop("analysis_bundle", None)
                            log_activity(
                                "Resume Parsed",
                                f"{parsed.source_filename} ({len(parsed.skills)} skills, {parsed.page_count} page(s))",
                                category="upload",
                            )
                            st.success(
                                f"Successfully parsed **{parsed.source_filename}** (`{parsed.resume_id}`)."
                            )
                        except ResumeParseError as exc:
                            st.error(f"Resume validation failed: {exc}")
                        except Exception as exc:
                            st.error(f"Unexpected parsing error: {exc}")

    with right:
        existing = st.session_state.get("parsed_resume")
        with st.container(border=True):
            st.markdown(
                f'<div class="resq-section-heading">{lucide_icon("file-text", 18, "#111827")} Active Resume Summary</div>',
                unsafe_allow_html=True,
            )
            if existing:
                st.markdown(
                    f"""
                    <div style="font-size:0.86rem;color:#374151;line-height:1.65;">
                        <div><strong>Filename:</strong> {html.escape(existing.source_filename)}</div>
                        <div><strong>Format / Pages:</strong> {existing.file_type.upper()} · {existing.page_count} page(s)</div>
                        <div><strong>Extracted Skills:</strong> {len(existing.skills)}</div>
                        <div><strong>Experience:</strong> {existing.total_experience_years:.1f} yr(s) ({len(existing.experience)} role(s))</div>
                        <div><strong>Projects:</strong> {len(existing.projects)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                for w in existing.warnings:
                    st.warning(w)

                st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
                b1, b2 = st.columns(2)
                with b1:
                    if st.button("View Full Analysis", icon=":material/description:", type="primary", width="stretch"):
                        navigate_to("resume_analysis")
                with b2:
                    if st.button("Remove Resume", icon=":material/delete:", width="stretch"):
                        engine.delete_resume_data(existing.resume_id)
                        st.session_state.pop("parsed_resume", None)
                        st.session_state.pop("analysis_bundle", None)
                        st.session_state["last_resume_sha256"] = None
                        log_activity("Resume Removed", existing.source_filename)
                        st.rerun()
            else:
                st.caption("No resume loaded yet. Upload a PDF, DOCX, or TXT file on the left.")


def render_job_description_page(engine: MatchingEngine) -> None:
    """Render Page 4: Job Description Input, structured extraction & full match trigger."""
    render_page_header(
        title="Job Description",
        subtitle="Paste a target job posting or load a sample role to extract required vs. preferred skills and run Hybrid RAG matching.",
    )
    use_llm = bool(st.session_state.get("use_llm", False))
    retrieval_mode = st.session_state.get("retrieval_mode", "hybrid")

    pairs = _load_sample_eval_pairs()
    col_in, col_out = st.columns([1.2, 1.0], gap="large")

    with col_in:
        with st.container(border=True):
            top_a, top_b = st.columns([2, 1.2])
            with top_a:
                st.markdown(
                    f'<div class="resq-section-heading">{lucide_icon("briefcase", 18, "#111827")} Target Role Specification</div>',
                    unsafe_allow_html=True,
                )
            with top_b:
                if pairs and st.button("Load Sample JD", icon=":material/content_paste:", width="stretch"):
                    st.session_state["jd_raw_text"] = pairs[0]["job_text"]
                    st.rerun()

            company_input = st.text_input(
                "Company Name (optional)",
                value=st.session_state.get("jd_company_name", ""),
                placeholder="e.g. SynthLabs Inc.",
            )
            st.session_state["jd_company_name"] = company_input

            jd_text = st.text_area(
                "Job Description Text",
                value=st.session_state.get("jd_raw_text", ""),
                height=310,
                placeholder="Job Title: Applied NLP & RAG Engineer\nExperience Required: 2+ years...\nRequired Skills:\n- Python, SQL...",
            )

            btn_a, btn_b = st.columns(2)
            with btn_a:
                if st.button("Analyze Job Description", icon=":material/analytics:", width="stretch"):
                    try:
                        with st.spinner("Extracting title, skills, qualifications, and responsibilities..."):
                            parsed_job = engine.analyze_job(jd_text, use_llm=use_llm)
                            st.session_state["jd_raw_text"] = jd_text
                            st.session_state["parsed_job"] = parsed_job
                            st.session_state.pop("analysis_bundle", None)
                            log_activity("Job Description Analyzed", parsed_job.job_title, category="job")
                        st.success(f"Analyzed **{parsed_job.job_title}** (`{parsed_job.extraction_method}`).")
                    except Exception as exc:
                        st.error(f"Could not analyze job description: {exc}")

            with btn_b:
                if st.button("Analyze & Run Full Match", icon=":material/bolt:", type="primary", width="stretch"):
                    try:
                        parsed_job = engine.analyze_job(jd_text, use_llm=use_llm)
                        st.session_state["jd_raw_text"] = jd_text
                        st.session_state["parsed_job"] = parsed_job
                        log_activity("Job Description Analyzed", parsed_job.job_title, category="job")
                        if st.session_state.get("parsed_resume") is None:
                            st.warning("Job analyzed! Now upload a resume to run full matching.")
                        else:
                            ok = run_analysis_with_progress(engine, retrieval_mode=retrieval_mode, use_llm=use_llm)
                            if ok:
                                st.success("Full match complete!")
                    except Exception as exc:
                        st.error(f"Error: {exc}")

    with col_out:
        job = st.session_state.get("parsed_job")
        with st.container(border=True):
            st.markdown(
                f'<div class="resq-section-heading">{lucide_icon("check-circle", 18, "#3F6212")} Extracted Requirements</div>',
                unsafe_allow_html=True,
            )
            if job:
                company = st.session_state.get("jd_company_name", "").strip()
                header_line = f"{job.job_title}" + (f" · {company}" if company else "")
                st.markdown(f"**{header_line}**")
                st.caption(f"Method: `{job.extraction_method}` · ID: `{job.job_id}`")

                st.markdown("**Required Skills**")
                st.markdown(render_badge_list(job.required_skills, "matched"), unsafe_allow_html=True)

                st.markdown("<div style='margin-top:0.55rem'><strong>Preferred Skills</strong></div>", unsafe_allow_html=True)
                st.markdown(render_badge_list(job.preferred_skills, "lavender"), unsafe_allow_html=True)

                st.markdown("<div style='margin-top:0.55rem'><strong>Experience & Qualifications</strong></div>", unsafe_allow_html=True)
                st.write(f"- **Experience:** {job.experience_requirement.raw_text or 'Not specified'}")
                st.write(
                    "- **Education:** "
                    + ("; ".join(job.educational_qualifications) or "Not specified")
                )

                if job.responsibilities:
                    st.markdown("**Responsibilities**")
                    for r in job.responsibilities[:5]:
                        st.markdown(f"- {r}")

                for w in job.warnings:
                    st.warning(w)

                if st.session_state.get("analysis_bundle"):
                    if st.button("Open Job Matching Results", icon=":material/track_changes:", type="primary", width="stretch"):
                        navigate_to("matching")
            else:
                st.caption("Paste a job description on the left and click **Analyze Job Description** to inspect structured requirements.")

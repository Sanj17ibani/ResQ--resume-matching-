"""Application shell: Dark charcoal sidebar navigation & clean top header bar."""

from __future__ import annotations

import html
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from config.settings import get_settings
from modules.matching_engine import MatchingEngine
from ui.icons import logo_svg
from ui.state import log_activity, navigate_to, verify_dataset_integrity


@dataclass(frozen=True)
class NavItem:
    page_id: str
    label: str
    icon: str
    group: str


NAV_ITEMS: list[NavItem] = [
    NavItem("dashboard", "Dashboard", ":material/dashboard:", "Overview"),
    NavItem("upload", "Resume Upload", ":material/upload_file:", "Workspace"),
    NavItem("resume_analysis", "Resume Analysis", ":material/description:", "Workspace"),
    NavItem("job_description", "Job Description", ":material/work_outline:", "Workspace"),
    NavItem("matching", "Job Matching", ":material/track_changes:", "Intelligence"),
    NavItem("skill_gap", "Skill Gap Analysis", ":material/hub:", "Intelligence"),
    NavItem("explainable_ai", "Explainable AI", ":material/psychology:", "Intelligence"),
    NavItem("improvement", "Resume Improvement", ":material/auto_fix_high:", "Advisory"),
    NavItem("job_roles", "Job Recommendations", ":material/explore:", "Advisory"),
]

PAGE_TITLES: dict[str, str] = {item.page_id: item.label for item in NAV_ITEMS}


def render_sidebar(engine: MatchingEngine) -> str:
    """Render the dark charcoal SaaS sidebar with grouped navigation and profile footer."""
    settings = get_settings()
    current_page = st.session_state.get("current_page", "dashboard")

    with st.sidebar:
        # Brand lockup with custom SVG mark
        st.markdown(
            f"""
            <div class="resq-brand">
                {logo_svg(size=36, bg="#22262E")}
                <div>
                    <div class="resq-brand-name">{html.escape(settings.app_name)}</div>
                    <div class="resq-brand-tag">{html.escape(settings.app_tagline)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Grouped navigation
        last_group = ""
        for item in NAV_ITEMS:
            if item.group != last_group:
                st.markdown(
                    f'<div class="resq-nav-group-label">{html.escape(item.group)}</div>',
                    unsafe_allow_html=True,
                )
                last_group = item.group

            is_active = current_page == item.page_id
            if st.button(
                item.label,
                key=f"nav_{item.page_id}",
                icon=item.icon,
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                if not is_active:
                    navigate_to(item.page_id)

        st.divider()

        # Compact pipeline controls inside sidebar
        retrieval_mode = st.selectbox(
            "Retrieval Strategy",
            options=["hybrid", "vector", "bm25", "reranked"],
            index=["hybrid", "vector", "bm25", "reranked"].index(
                st.session_state.get("retrieval_mode", "hybrid")
            ),
            help="Hybrid (BM25 + Vector RRF) is recommended. 'reranked' adds Cross-Encoder scoring.",
        )
        st.session_state["retrieval_mode"] = retrieval_mode

        use_llm = st.toggle(
            "Gemini AI Explanations",
            value=bool(st.session_state.get("use_llm", False)),
            disabled=not engine.llm_client.is_configured,
            help=(
                "Uses Google Gemini when GEMINI_API_KEY is configured in .env. "
                "Only use anonymized resumes on the Free Tier."
            ),
        )
        st.session_state["use_llm"] = use_llm

        if not engine.llm_client.is_configured:
            st.caption("Offline deterministic mode active (no API key in .env).")

        # Bottom profile card
        resume = st.session_state.get("parsed_resume")
        profile_sub = resume.source_filename[:22] if resume else f"Env: {settings.app_env}"
        st.markdown(
            f"""
            <div class="resq-sidebar-profile">
                <div class="resq-avatar">RQ</div>
                <div style="min-width:0;">
                    <div class="resq-profile-name">Career Workspace</div>
                    <div class="resq-profile-role" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
                        {html.escape(profile_sub)}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return current_page


def render_top_header(engine: MatchingEngine, current_page: str) -> None:
    """Render a clean top header bar with breadcrumb, quick jump search, notifications, settings & profile."""
    page_label = PAGE_TITLES.get(current_page, "Dashboard")
    bundle = st.session_state.get("analysis_bundle")
    activity_count = len(st.session_state.get("activity_log", []))

    col_crumb, col_search, col_notif, col_settings, col_profile = st.columns(
        [4.5, 1.35, 1.15, 1.15, 1.35], gap="small"
    )

    with col_crumb:
        mode = st.session_state.get("retrieval_mode", "hybrid").upper()
        llm_status = "Gemini Active" if (st.session_state.get("use_llm") and engine.llm_client.is_configured) else "Deterministic Mode"
        dot_color = "#65A30D" if bundle else "#9CA3AF"
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:0.75rem;flex-wrap:wrap;padding-top:0.25rem;">
                <div class="resq-breadcrumb">
                    <span>ResQ</span>
                    <span>/</span>
                    <strong>{html.escape(page_label)}</strong>
                </div>
                <span class="resq-status-pill">
                    <span class="resq-status-dot" style="background:{dot_color};"></span>
                    {html.escape(mode)} · {html.escape(llm_status)}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_search:
        with st.popover("Search", icon=":material/search:", width="stretch"):
            st.markdown("**Quick Jump & Skill Lookup**")
            q = st.text_input("Search pages or loaded skills", key="header_search_q", placeholder="e.g. Python, Gap, RAG...")
            q_low = q.strip().lower()
            matching_pages = [
                item for item in NAV_ITEMS
                if not q_low or q_low in item.label.lower()
            ]
            for item in matching_pages[:5]:
                if st.button(item.label, key=f"hdr_jump_{item.page_id}", icon=item.icon, width="stretch"):
                    navigate_to(item.page_id)

            resume = st.session_state.get("parsed_resume")
            if resume and q_low:
                hits = [s for s in resume.skills if q_low in s.lower()]
                if hits:
                    st.caption("Matched in loaded resume: " + ", ".join(hits[:8]))

    with col_notif:
        notif_label = f"Alerts ({activity_count})" if activity_count else "Alerts"
        with st.popover(notif_label, icon=":material/notifications:", width="stretch"):
            st.markdown("**Recent Activity & System Alerts**")
            logs = st.session_state.get("activity_log", [])
            if not logs:
                st.caption("No activity recorded in this session yet.")
            else:
                for entry in logs[:6]:
                    st.markdown(f"**{entry['action']}** — {entry['detail']}")
                    st.caption(entry["timestamp"])

    with col_settings:
        with st.popover("Settings", icon=":material/tune:", width="stretch"):
            st.markdown("**Workspace & Integrity**")
            st.caption(f"Embedding: `{engine.embedder.model_name}`")
            st.caption(f"Extraction LLM: `{engine.llm_client.extraction_model}`")
            st.caption(f"Reasoning LLM: `{engine.llm_client.reasoning_model}`")

            if st.button("Verify Dataset SHA-256", icon=":material/verified_user:", width="stretch"):
                st.session_state["show_integrity_panel"] = True

            if st.button("Clear Session & Vectors", icon=":material/delete_outline:", width="stretch"):
                res = st.session_state.get("parsed_resume")
                if res is not None:
                    engine.delete_resume_data(res.resume_id)
                for key in (
                    "parsed_resume",
                    "parsed_job",
                    "jd_raw_text",
                    "analysis_bundle",
                    "last_resume_sha256",
                    "last_analyzed_at",
                ):
                    st.session_state.pop(key, None)
                st.session_state["activity_log"] = []
                st.session_state["matching_history"] = []
                log_activity("Session Reset", "Cleared uploaded resume, JD, and stored vectors.")
                st.rerun()

    with col_profile:
        with st.popover("Profile", icon=":material/account_circle:", width="stretch"):
            st.markdown("**ResQ Career Workspace**")
            res = st.session_state.get("parsed_resume")
            if res:
                st.caption(f"Active resume: `{res.source_filename}`")
                st.caption(f"Resume ID: `{res.resume_id}`")
            else:
                st.caption("No active resume loaded.")
            if st.button("Go to Resume Upload", icon=":material/upload_file:", width="stretch"):
                navigate_to("upload")

    st.markdown('<div style="border-bottom:1px solid #E5E7EB;margin:0.35rem 0 1.05rem 0;"></div>', unsafe_allow_html=True)

    # Optional SHA-256 integrity drawer when requested from Settings
    if st.session_state.get("show_integrity_panel"):
        with st.container(border=True):
            h1, h2 = st.columns([5, 1])
            with h1:
                st.markdown("**SHA-256 Dataset Integrity & Verification**")
                st.caption("Live cryptographic checksums computed directly from local processed datasets.")
            with h2:
                if st.button("Close", key="close_integrity", width="stretch"):
                    st.session_state["show_integrity_panel"] = False
                    st.rerun()
            rows = verify_dataset_integrity()
            display_rows = [
                {k: v for k, v in r.items() if k != "full_sha256"}
                for r in rows
            ]
            st.dataframe(pd.DataFrame(display_rows), width="stretch", hide_index=True)

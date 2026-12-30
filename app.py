"""ResQ — Explainable AI-Powered Resume Matching Platform (Streamlit Entry Point)."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config.settings import PROJECT_ROOT, get_settings
from modules.matching_engine import MatchingEngine
from ui.dashboard import (
    render_home_dashboard,
    render_job_description_page,
    render_resume_upload_page,
)
from ui.matching_results import (
    render_explainable_ai_page,
    render_matching_results_page,
    render_skill_gap_page,
)
from ui.recommendations import render_job_roles_page, render_recommendations_page
from ui.resume_analysis import render_resume_analysis_page
from ui.shell import render_sidebar, render_top_header
from ui.state import ensure_state_defaults
from ui.styles import apply_saas_theme

_FAVICON_PATH = PROJECT_ROOT / "assets" / "resq_favicon.svg"

st.set_page_config(
    page_title="ResQ | Match Smarter. Grow Further.",
    page_icon=str(_FAVICON_PATH) if _FAVICON_PATH.exists() else ":material/track_changes:",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_saas_theme()
ensure_state_defaults()


@st.cache_resource(show_spinner="Initializing ResQ AI & Vector Engine...")
def get_engine() -> MatchingEngine:
    """Create and cache a single MatchingEngine instance across Streamlit reruns."""
    return MatchingEngine()


engine = get_engine()

# Render dark charcoal sidebar & clean top header bar
active_page = render_sidebar(engine)
render_top_header(engine, active_page)

# Route to the active workspace view
if active_page == "dashboard":
    render_home_dashboard(engine)
elif active_page == "upload":
    render_resume_upload_page(engine)
elif active_page == "resume_analysis":
    render_resume_analysis_page()
elif active_page == "job_description":
    render_job_description_page(engine)
elif active_page == "matching":
    render_matching_results_page()
elif active_page == "skill_gap":
    render_skill_gap_page()
elif active_page == "explainable_ai":
    render_explainable_ai_page(engine)
elif active_page == "improvement":
    render_recommendations_page()
elif active_page == "job_roles":
    render_job_roles_page()

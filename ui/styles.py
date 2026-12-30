"""ResQ SaaS Design System CSS — Charcoal Sidebar, Soft Grey Workspace, Lime & Lavender Accents."""

from __future__ import annotations

import streamlit as st

SAAS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --resq-sidebar-bg: #14161A;
  --resq-sidebar-surface: #1C2026;
  --resq-sidebar-hover: #232830;
  --resq-sidebar-border: #262B33;
  --resq-sidebar-text: #C9D1DC;
  --resq-sidebar-muted: #7B8494;

  --resq-canvas: #F3F4F6;
  --resq-card: #FFFFFF;
  --resq-border: #E6E8EC;
  --resq-border-strong: #D4D8DF;
  --resq-ink: #111827;
  --resq-ink-soft: #4B5563;
  --resq-muted: #6B7280;

  --resq-lime: #B7F34D;
  --resq-lime-hover: #A8EA36;
  --resq-lime-ink: #111317;
  --resq-lime-soft: #F0FCE0;
  --resq-lime-text: #3F6212;

  --resq-lavender: #8B5CF6;
  --resq-lavender-soft: #F3F0FF;
  --resq-lavender-border: #DDD6FE;
  --resq-lavender-text: #5B21B6;

  --resq-success-bg: #DCFCE7;
  --resq-success-fg: #15803D;
  --resq-warn-bg: #FEF3C7;
  --resq-warn-fg: #B45309;
  --resq-info-bg: #E0F2FE;
  --resq-info-fg: #0369A1;
  --resq-danger-bg: #FEE2E2;
  --resq-danger-fg: #B91C1C;

  --resq-radius: 16px;
  --resq-radius-sm: 10px;
  --resq-shadow: 0 1px 2px rgba(16, 24, 40, 0.04), 0 4px 14px rgba(16, 24, 40, 0.03);
}

/* Global typography & workspace background */
html, body, [class*="css"], .stApp {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
  color: var(--resq-ink);
  -webkit-font-smoothing: antialiased;
}

.stApp {
  background-color: var(--resq-canvas) !important;
}

/* Hide Streamlit chrome clutter while keeping sidebar toggle reachable on mobile */
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
  display: none !important;
}
header[data-testid="stHeader"] {
  background: transparent !important;
  height: 2.2rem !important;
  pointer-events: none;
}
header[data-testid="stHeader"] button {
  pointer-events: auto;
  background: #FFFFFF !important;
  border: 1px solid var(--resq-border) !important;
  border-radius: 10px !important;
  color: var(--resq-ink) !important;
  box-shadow: var(--resq-shadow) !important;
}

/* Main workspace padding */
.block-container {
  padding-top: 1.1rem !important;
  padding-bottom: 2.5rem !important;
  padding-left: 2rem !important;
  padding-right: 2rem !important;
  max-width: 1440px !important;
}

/* =========================================================================
   DARK CHARCOAL SIDEBAR
   ========================================================================= */
section[data-testid="stSidebar"] {
  background-color: var(--resq-sidebar-bg) !important;
  border-right: 1px solid var(--resq-sidebar-border) !important;
  min-width: 268px !important;
  max-width: 268px !important;
}

section[data-testid="stSidebar"] > div:first-child {
  background-color: var(--resq-sidebar-bg) !important;
  padding-top: 1rem !important;
  padding-left: 0.9rem !important;
  padding-right: 0.9rem !important;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stCaption {
  color: var(--resq-sidebar-text);
}

section[data-testid="stSidebar"] hr {
  border-color: var(--resq-sidebar-border) !important;
  margin: 0.7rem 0 !important;
}

/* Sidebar brand header */
.resq-brand {
  display: flex;
  align-items: center;
  gap: 0.7rem;
  padding: 0.35rem 0.35rem 0.9rem 0.35rem;
  border-bottom: 1px solid var(--resq-sidebar-border);
  margin-bottom: 0.85rem;
}
.resq-brand-name {
  color: #FFFFFF !important;
  font-size: 1.2rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.15;
}
.resq-brand-tag {
  color: var(--resq-lime) !important;
  font-size: 0.69rem;
  font-weight: 500;
  letter-spacing: 0.01em;
  margin-top: 2px;
}

.resq-nav-group-label {
  color: var(--resq-sidebar-muted) !important;
  font-size: 0.66rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  padding: 0.55rem 0.55rem 0.25rem 0.55rem;
}

/* Sidebar navigation buttons (inactive = secondary, active = primary lime!) */
section[data-testid="stSidebar"] div[data-testid="stButton"] > button {
  justify-content: flex-start !important;
  text-align: left !important;
  border-radius: 10px !important;
  padding: 0.5rem 0.7rem !important;
  min-height: 2.35rem !important;
  font-size: 0.855rem !important;
  font-weight: 500 !important;
  border: 1px solid transparent !important;
  background-color: transparent !important;
  color: var(--resq-sidebar-text) !important;
  transition: background-color 0.14s ease, color 0.14s ease, transform 0.1s ease !important;
  box-shadow: none !important;
  margin-bottom: 0.1rem !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover {
  background-color: var(--resq-sidebar-hover) !important;
  color: #FFFFFF !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] > button p {
  color: inherit !important;
  font-weight: inherit !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"] {
  background-color: var(--resq-lime) !important;
  color: var(--resq-lime-ink) !important;
  font-weight: 600 !important;
  border-color: var(--resq-lime) !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"]:hover {
  background-color: var(--resq-lime-hover) !important;
  color: var(--resq-lime-ink) !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"] p,
section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"] span {
  color: var(--resq-lime-ink) !important;
  font-weight: 600 !important;
}

/* Sidebar selectbox & toggle contrast */
section[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background-color: var(--resq-sidebar-surface) !important;
  border-color: var(--resq-sidebar-border) !important;
  color: #FFFFFF !important;
  border-radius: 10px !important;
}
section[data-testid="stSidebar"] [data-baseweb="select"] span {
  color: #F3F4F6 !important;
}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] svg {
  fill: #9CA3AF !important;
}
section[data-testid="stSidebar"] [data-testid="stToggle"] label span {
  color: var(--resq-sidebar-text) !important;
  font-size: 0.82rem !important;
}

/* Sidebar profile card */
.resq-sidebar-profile {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  background: var(--resq-sidebar-surface);
  border: 1px solid var(--resq-sidebar-border);
  border-radius: 12px;
  padding: 0.6rem 0.7rem;
  margin-top: 0.5rem;
}
.resq-avatar {
  width: 34px;
  height: 34px;
  border-radius: 10px;
  background: var(--resq-lime);
  color: #111317;
  font-weight: 700;
  font-size: 0.8rem;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.resq-profile-name {
  color: #FFFFFF !important;
  font-size: 0.82rem;
  font-weight: 600;
  line-height: 1.2;
}
.resq-profile-role {
  color: var(--resq-sidebar-muted) !important;
  font-size: 0.71rem;
  line-height: 1.2;
}

/* Sidebar collapse button visibility */
button[data-testid="stSidebarCollapseButton"] {
  background: var(--resq-sidebar-surface) !important;
  color: #E5E7EB !important;
  border-radius: 8px !important;
}

/* =========================================================================
   TOP HEADER BAR
   ========================================================================= */
.resq-topbar-wrap {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding: 0.15rem 0 0.9rem 0;
  margin-bottom: 0.75rem;
  border-bottom: 1px solid var(--resq-border);
}
.resq-breadcrumb {
  font-size: 0.78rem;
  color: var(--resq-muted);
  font-weight: 500;
  display: flex;
  align-items: center;
  gap: 0.35rem;
}
.resq-breadcrumb strong {
  color: var(--resq-ink);
  font-weight: 600;
}
.resq-status-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.38rem;
  padding: 0.28rem 0.65rem;
  border-radius: 999px;
  font-size: 0.73rem;
  font-weight: 600;
  border: 1px solid var(--resq-border);
  background: #FFFFFF;
  color: var(--resq-ink-soft);
}
.resq-status-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  display: inline-block;
}

/* =========================================================================
   MAIN WORKSPACE TYPOGRAPHY & BUTTONS
   ========================================================================= */
.resq-greeting {
  font-size: 0.85rem;
  font-weight: 600;
  color: var(--resq-lime-text);
  background: var(--resq-lime-soft);
  border: 1px solid #D9F99D;
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.24rem 0.7rem;
  border-radius: 999px;
  margin-bottom: 0.55rem;
}
.resq-page-title {
  font-size: 1.85rem;
  font-weight: 800;
  color: var(--resq-ink);
  letter-spacing: -0.03em;
  line-height: 1.18;
  margin: 0 0 0.3rem 0;
}
.resq-page-subtitle {
  font-size: 0.94rem;
  color: var(--resq-muted);
  margin: 0 0 1.25rem 0;
  line-height: 1.45;
}

/* Primary workspace CTA buttons: crisp lime-green fill + dark charcoal ink */
.stMain div[data-testid="stButton"] > button[kind="primary"] {
  background-color: var(--resq-lime) !important;
  color: var(--resq-lime-ink) !important;
  border: 1px solid #A3E635 !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  font-size: 0.88rem !important;
  padding: 0.52rem 1.05rem !important;
  box-shadow: 0 1px 2px rgba(17, 24, 39, 0.06) !important;
  transition: background-color 0.14s ease, transform 0.1s ease !important;
}
.stMain div[data-testid="stButton"] > button[kind="primary"]:hover {
  background-color: var(--resq-lime-hover) !important;
  color: var(--resq-lime-ink) !important;
}
.stMain div[data-testid="stButton"] > button[kind="primary"] p,
.stMain div[data-testid="stButton"] > button[kind="primary"] span {
  color: var(--resq-lime-ink) !important;
}

.stMain div[data-testid="stButton"] > button[kind="secondary"],
.stMain div[data-testid="stDownloadButton"] > button {
  background-color: #FFFFFF !important;
  color: var(--resq-ink) !important;
  border: 1px solid var(--resq-border-strong) !important;
  border-radius: 10px !important;
  font-weight: 500 !important;
  font-size: 0.86rem !important;
  padding: 0.48rem 0.95rem !important;
  transition: background-color 0.14s ease, border-color 0.14s ease !important;
}
.stMain div[data-testid="stButton"] > button[kind="secondary"]:hover,
.stMain div[data-testid="stDownloadButton"] > button:hover {
  background-color: #F9FAFB !important;
  border-color: #9CA3AF !important;
}

/* Header popover & icon buttons */
.stMain div[data-testid="stPopover"] > button {
  background-color: #FFFFFF !important;
  color: var(--resq-ink) !important;
  border: 1px solid var(--resq-border) !important;
  border-radius: 10px !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  min-height: 2.3rem !important;
  padding: 0.25rem 0.65rem !important;
  box-shadow: var(--resq-shadow) !important;
}
.stMain div[data-testid="stPopover"] > button:hover {
  background-color: #F9FAFB !important;
  border-color: var(--resq-border-strong) !important;
}

/* =========================================================================
   WHITE ROUNDED CARDS & SURFACES
   ========================================================================= */
.resq-card {
  background: var(--resq-card);
  border: 1px solid var(--resq-border);
  border-radius: var(--resq-radius);
  padding: 1.2rem 1.3rem;
  box-shadow: var(--resq-shadow);
  margin-bottom: 0.95rem;
  transition: border-color 0.16s ease, box-shadow 0.16s ease;
}
.resq-card:hover {
  border-color: #D1D5DB;
}
.resq-card-dark {
  background: var(--resq-sidebar-bg);
  border: 1px solid var(--resq-sidebar-border);
  color: #FFFFFF;
}
.resq-card-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.75rem;
}
.resq-card-title {
  font-size: 0.84rem;
  font-weight: 600;
  color: var(--resq-ink-soft);
  letter-spacing: -0.01em;
}
.resq-card-dark .resq-card-title {
  color: #9CA3AF;
}
.resq-icon-box {
  width: 34px;
  height: 34px;
  border-radius: 10px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: #F3F4F6;
  color: var(--resq-ink);
  flex-shrink: 0;
}
.resq-icon-box.lime { background: var(--resq-lime-soft); color: var(--resq-lime-text); }
.resq-icon-box.lavender { background: var(--resq-lavender-soft); color: var(--resq-lavender-text); }
.resq-icon-box.dark { background: #232830; color: var(--resq-lime); }

.resq-kpi-value {
  font-size: 1.75rem;
  font-weight: 800;
  color: var(--resq-ink);
  letter-spacing: -0.03em;
  line-height: 1.1;
  font-variant-numeric: tabular-nums;
}
.resq-card-dark .resq-kpi-value { color: #FFFFFF; }
.resq-kpi-sub {
  font-size: 0.78rem;
  color: var(--resq-muted);
  margin-top: 0.35rem;
  line-height: 1.35;
}
.resq-card-dark .resq-kpi-sub { color: #9CA3AF; }

/* Native Streamlit bordered containers -> match SaaS card tokens */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: #FFFFFF !important;
  border: 1px solid var(--resq-border) !important;
  border-radius: var(--resq-radius) !important;
  box-shadow: var(--resq-shadow) !important;
  padding: 0.25rem 0.35rem !important;
}

/* Badges & Skill Pills */
.resq-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.28rem;
  padding: 0.2rem 0.58rem;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 600;
  line-height: 1.25;
  white-space: nowrap;
  margin: 0.14rem 0.25rem 0.14rem 0;
}
.resq-badge-matched { background: var(--resq-success-bg); color: var(--resq-success-fg); }
.resq-badge-partial { background: var(--resq-warn-bg); color: var(--resq-warn-fg); }
.resq-badge-transferable { background: var(--resq-info-bg); color: var(--resq-info-fg); }
.resq-badge-missing { background: var(--resq-danger-bg); color: var(--resq-danger-fg); }
.resq-badge-lavender { background: var(--resq-lavender-soft); color: var(--resq-lavender-text); border: 1px solid var(--resq-lavender-border); }
.resq-badge-lime { background: var(--resq-lime-soft); color: var(--resq-lime-text); border: 1px solid #D9F99D; }
.resq-badge-neutral { background: #F3F4F6; color: #374151; border: 1px solid #E5E7EB; }

.resq-section-heading {
  font-size: 1rem;
  font-weight: 700;
  color: var(--resq-ink);
  letter-spacing: -0.015em;
  margin: 0 0 0.7rem 0;
  display: flex;
  align-items: center;
  gap: 0.45rem;
}

/* Empty State */
.resq-empty {
  background: #FFFFFF;
  border: 1.5px dashed var(--resq-border-strong);
  border-radius: var(--resq-radius);
  padding: 2.3rem 1.8rem;
  text-align: center;
  margin: 0.5rem 0 1.2rem 0;
}
.resq-empty-icon {
  width: 52px;
  height: 52px;
  border-radius: 14px;
  background: var(--resq-lime-soft);
  color: var(--resq-lime-text);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 0.85rem;
}
.resq-empty h3 {
  font-size: 1.12rem;
  font-weight: 700;
  color: var(--resq-ink);
  margin: 0 0 0.35rem 0;
}
.resq-empty p {
  font-size: 0.88rem;
  color: var(--resq-muted);
  max-width: 480px;
  margin: 0 auto;
  line-height: 1.5;
}

/* Disclaimer strip */
.resq-notice {
  background: #FFFFFF;
  border: 1px solid var(--resq-border);
  border-left: 3.5px solid var(--resq-lavender);
  border-radius: 12px;
  padding: 0.75rem 1rem;
  font-size: 0.82rem;
  color: var(--resq-ink-soft);
  line-height: 1.48;
  margin: 0.75rem 0 1rem 0;
}
.resq-notice strong { color: var(--resq-ink); }

/* Activity timeline item */
.resq-activity-item {
  display: flex;
  align-items: flex-start;
  gap: 0.7rem;
  padding: 0.58rem 0;
  border-bottom: 1px solid #F1F3F5;
}
.resq-activity-item:last-child { border-bottom: none; padding-bottom: 0; }
.resq-activity-dot {
  width: 8px;
  height: 8px;
  border-radius: 999px;
  background: var(--resq-lime);
  border: 2px solid var(--resq-lime-text);
  margin-top: 0.38rem;
  flex-shrink: 0;
}
.resq-activity-title { font-size: 0.83rem; font-weight: 600; color: var(--resq-ink); line-height: 1.3; }
.resq-activity-meta { font-size: 0.74rem; color: var(--resq-muted); margin-top: 0.1rem; }

/* Circular SVG Progress Ring */
.resq-ring-wrap {
  display: flex;
  align-items: center;
  gap: 1.1rem;
}

/* File Uploader polish */
[data-testid="stFileUploader"] section {
  background: #FFFFFF !important;
  border: 2px dashed #CBD5E1 !important;
  border-radius: var(--resq-radius) !important;
  padding: 1.7rem 1.4rem !important;
  transition: border-color 0.15s ease, background-color 0.15s ease !important;
}
[data-testid="stFileUploader"] section:hover {
  border-color: #84CC16 !important;
  background: #FAFFF2 !important;
}

/* Tabs polish */
button[data-baseweb="tab"] {
  font-size: 0.85rem !important;
  font-weight: 600 !important;
  color: var(--resq-muted) !important;
  padding: 0.55rem 0.9rem !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: var(--resq-ink) !important;
}
div[data-baseweb="tab-highlight"] {
  background-color: #84CC16 !important;
  height: 2.5px !important;
}

/* Expanders */
div[data-testid="stExpander"] {
  background: #FFFFFF !important;
  border: 1px solid var(--resq-border) !important;
  border-radius: 14px !important;
  overflow: hidden;
  box-shadow: var(--resq-shadow);
  margin-bottom: 0.65rem;
}

/* Text inputs & areas */
.stMain textarea, .stMain input[type="text"] {
  background-color: #FFFFFF !important;
  border: 1px solid var(--resq-border-strong) !important;
  border-radius: 12px !important;
  font-size: 0.88rem !important;
  color: var(--resq-ink) !important;
}
.stMain textarea:focus, .stMain input[type="text"]:focus {
  border-color: #84CC16 !important;
  box-shadow: 0 0 0 3px rgba(183, 243, 77, 0.28) !important;
}

/* Responsive tweaks for tablet & mobile */
@media (max-width: 1024px) {
  .block-container {
    padding-left: 1.25rem !important;
    padding-right: 1.25rem !important;
  }
  .resq-page-title { font-size: 1.55rem; }
}
@media (max-width: 768px) {
  .block-container {
    padding-left: 0.85rem !important;
    padding-right: 0.85rem !important;
    padding-top: 0.8rem !important;
  }
  .resq-page-title { font-size: 1.35rem; }
  .resq-kpi-value { font-size: 1.45rem; }
  .resq-card { padding: 1rem; }
  .resq-topbar-wrap { flex-direction: column; align-items: flex-start; gap: 0.5rem; }
}
</style>
""".strip()


def apply_saas_theme() -> None:
    """Inject the ResQ SaaS design system CSS."""
    st.markdown(SAAS_CSS, unsafe_allow_html=True)

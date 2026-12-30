"""Reusable SaaS UI components & Plotly visualizations styled for ResQ."""

from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

from schemas.matching import JobRoleRecommendation, MatchScoreBreakdown, SkillGapReport
from ui.icons import lucide_icon

# Cohesive Plotly chart typography & colors matching the ResQ SaaS design tokens
_PLOT_FONT = dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color="#111827")


def render_page_header(
    title: str,
    subtitle: str,
    eyebrow: str | None = None,
) -> None:
    """Render a crisp SaaS page title header with optional pill eyebrow."""
    eyebrow_html = ""
    if eyebrow:
        eyebrow_html = f'<div class="resq-greeting">{html.escape(eyebrow)}</div>'
    st.markdown(
        f"""
        {eyebrow_html}
        <h1 class="resq-page-title">{html.escape(title)}</h1>
        <p class="resq-page-subtitle">{html.escape(subtitle)}</p>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    title: str,
    value: str,
    subtitle: str,
    icon_name: str,
    icon_variant: str = "",
    dark: bool = False,
) -> None:
    """Render a clean rounded KPI card with a Lucide icon box."""
    card_cls = "resq-card resq-card-dark" if dark else "resq-card"
    icon_cls = f"resq-icon-box {icon_variant}".strip()
    icon_color = "#B7F34D" if dark else (
        "#3F6212" if icon_variant == "lime" else (
            "#5B21B6" if icon_variant == "lavender" else "#111827"
        )
    )
    svg = lucide_icon(icon_name, size=18, color=icon_color)
    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="resq-card-header">
                <span class="resq-card-title">{html.escape(title)}</span>
                <span class="{icon_cls}">{svg}</span>
            </div>
            <div class="resq-kpi-value">{html.escape(value)}</div>
            <div class="resq-kpi-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_badge_list(items: list[str], variant: str = "neutral") -> str:
    """Return HTML string of pill badges for skills/tags."""
    if not items:
        return '<span style="color:#6B7280;font-size:0.84rem;">None detected</span>'
    return "".join(
        f'<span class="resq-badge resq-badge-{variant}">{html.escape(item)}</span>'
        for item in items
    )


def render_empty_state(title: str, description: str, icon_name: str = "upload-cloud") -> None:
    """Render a clean centered dashed empty state card."""
    svg = lucide_icon(icon_name, size=24, color="#3F6212")
    st.markdown(
        f"""
        <div class="resq-empty">
            <div class="resq-empty-icon">{svg}</div>
            <h3>{html.escape(title)}</h3>
            <p>{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_notice(label: str, text: str) -> None:
    """Render a subtle white left-accented disclaimer/info bar."""
    st.markdown(
        f'<div class="resq-notice"><strong>{html.escape(label)}</strong> {html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def circular_progress_svg(score: float, size: int = 112, stroke: int = 10, dark: bool = False) -> str:
    """Generate a crisp SVG circular progress indicator for 0..100 match scores."""
    clamped = max(0.0, min(100.0, float(score)))
    radius = (size - stroke) / 2
    circumference = 2 * 3.14159265 * radius
    dash_offset = circumference * (1.0 - clamped / 100.0)
    track = "#262B33" if dark else "#EEF0F4"
    arc = (
        "#B7F34D" if dark else (
            "#65A30D" if clamped >= 75 else (
                "#7C3AED" if clamped >= 55 else (
                    "#D97706" if clamped >= 30 else "#DC2626"
                )
            )
        )
    )
    text_color = "#FFFFFF" if dark else "#111827"
    sub_color = "#9CA3AF" if dark else "#6B7280"
    cx = cy = size / 2
    return f"""
    <svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" style="display:block;flex-shrink:0;">
      <circle cx="{cx}" cy="{cy}" r="{radius}" fill="none" stroke="{track}" stroke-width="{stroke}"/>
      <circle cx="{cx}" cy="{cy}" r="{radius}" fill="none" stroke="{arc}" stroke-width="{stroke}"
              stroke-linecap="round" stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}"
              transform="rotate(-90 {cx} {cy})"/>
      <text x="50%" y="48%" dominant-baseline="middle" text-anchor="middle"
            fill="{text_color}" font-size="{int(size*0.24)}" font-weight="800"
            font-family="Inter, sans-serif">{clamped:.0f}</text>
      <text x="50%" y="66%" dominant-baseline="middle" text-anchor="middle"
            fill="{sub_color}" font-size="{int(size*0.105)}" font-weight="600"
            font-family="Inter, sans-serif">/ 100</text>
    </svg>
    """.strip()


def build_score_gauge(score: float, band: str) -> go.Figure:
    """Clean minimalist Plotly radial gauge styled to the ResQ Charcoal/Lime/Lavender palette."""
    bar_color = (
        "#65A30D" if score >= 75 else
        "#7C3AED" if score >= 55 else
        "#D97706" if score >= 30 else
        "#DC2626"
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "", "font": {"size": 38, "color": "#111827", "family": "Inter, sans-serif"}},
            title={"text": f"<b>{band}</b>", "font": {"size": 13, "color": "#4B5563"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#D1D5DB", "tickfont": {"size": 10, "color": "#6B7280"}},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#F3F4F6",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 30], "color": "#FEE2E2"},
                    {"range": [30, 55], "color": "#FEF3C7"},
                    {"range": [55, 75], "color": "#F3F0FF"},
                    {"range": [75, 100], "color": "#ECFCCB"},
                ],
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=_PLOT_FONT,
        height=270,
        margin=dict(l=22, r=22, t=42, b=10),
    )
    return fig


def build_component_bar_chart(breakdown: MatchScoreBreakdown) -> go.Figure:
    """Horizontal rounded comparison bars for the 4 deterministic scoring components."""
    labels, values, texts = [], [], []
    colors = ["#14161A", "#84CC16", "#8B5CF6", "#94A3B8"]
    for key in ("qualification", "project", "experience", "skill"):
        c = breakdown.components[key]
        labels.append(f"{c.name} ({c.effective_weight:.0%})")
        pct = round(c.raw_score * 100, 1)
        values.append(pct)
        texts.append(f"{pct:.0f}%  ·  {c.weighted_points:.1f} pts")

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            text=texts,
            textposition="outside",
            textfont=dict(size=11.5, color="#374151"),
            marker=dict(color=list(reversed(colors)), cornerradius=8),
            width=0.56,
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=_PLOT_FONT,
        xaxis=dict(range=[0, 128], showgrid=True, gridcolor="#EEF0F4", zeroline=False, title="Normalized Alignment (%)"),
        yaxis=dict(showgrid=False),
        height=270,
        margin=dict(l=10, r=25, t=20, b=36),
    )
    return fig


def build_gap_donut_chart(gap_report: SkillGapReport) -> go.Figure:
    """Minimal donut chart for skill coverage categories."""
    labels = ["Matched", "Partial", "Transferable", "Missing"]
    values = [
        len(gap_report.matched_skills),
        len(gap_report.partial_skills),
        len(gap_report.transferable_skills),
        len(gap_report.missing_skills),
    ]
    colors = ["#84CC16", "#F59E0B", "#8B5CF6", "#EF4444"]
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.64,
            marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
            textinfo="value",
            textfont=dict(size=12, color="#FFFFFF"),
            sort=False,
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=_PLOT_FONT,
        height=260,
        margin=dict(l=10, r=10, t=12, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5, font=dict(size=11)),
        annotations=[
            dict(
                text=f"<b>{sum(values)}</b><br><span style='font-size:10px;color:#6B7280'>skills</span>",
                x=0.5, y=0.5, showarrow=False, font=dict(size=18, color="#111827"),
            )
        ],
    )
    return fig


def build_skill_gap_hbar(gap_report: SkillGapReport) -> go.Figure:
    """Compact horizontal bar chart distinguishing matched vs transferable vs partial vs missing."""
    categories = ["Missing", "Partial", "Transferable", "Matched"]
    counts = [
        len(gap_report.missing_skills),
        len(gap_report.partial_skills),
        len(gap_report.transferable_skills),
        len(gap_report.matched_skills),
    ]
    colors = ["#EF4444", "#F59E0B", "#8B5CF6", "#84CC16"]
    fig = go.Figure(
        go.Bar(
            x=counts,
            y=categories,
            orientation="h",
            text=[str(v) for v in counts],
            textposition="outside",
            marker=dict(color=colors, cornerradius=7),
            width=0.54,
        )
    )
    max_x = max(counts) + 2 if counts else 5
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=_PLOT_FONT,
        xaxis=dict(range=[0, max_x], dtick=1, showgrid=True, gridcolor="#EEF0F4", zeroline=False),
        yaxis=dict(showgrid=False),
        height=220,
        margin=dict(l=8, r=24, t=10, b=24),
    )
    return fig


def build_role_comparison_chart(roles: list[JobRoleRecommendation]) -> go.Figure:
    """Horizontal bar chart comparing recommended job roles with lime top-pick highlight."""
    ordered = list(reversed(roles))
    max_score = max((r.alignment_score for r in ordered), default=0.0)
    bar_colors = [
        "#84CC16" if r.alignment_score == max_score else "#14161A"
        for r in ordered
    ]
    fig = go.Figure(
        go.Bar(
            x=[r.alignment_score for r in ordered],
            y=[r.role_title for r in ordered],
            orientation="h",
            text=[f"{r.alignment_score:.1f}%" for r in ordered],
            textposition="outside",
            textfont=dict(size=11.5, color="#374151"),
            marker=dict(color=bar_colors, cornerradius=8),
            width=0.56,
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=_PLOT_FONT,
        xaxis=dict(range=[0, 118], showgrid=True, gridcolor="#EEF0F4", zeroline=False, title="Skill Alignment Score (0–100)"),
        yaxis=dict(showgrid=False),
        height=290,
        margin=dict(l=12, r=26, t=16, b=36),
    )
    return fig

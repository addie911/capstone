"""Shared visual theme for the Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

#: Brand palette shared with the matplotlib figures and HTML reports.
COLORS = {
    "primary": "#1F4E79",
    "primary_light": "#D6E2EF",
    "accent": "#C9821B",
    "accent_light": "#F6E4C7",
    "ok": "#2E7D5B",
    "warn": "#C9821B",
    "risk": "#B23A48",
    "muted": "#6B7280",
    "grid": "#E5E7EB",
    "bg": "#F8FAFC",
    "text": "#111827",
}

SEQUENCE = [COLORS["primary"], COLORS["accent"], COLORS["ok"], COLORS["risk"], "#6C8EBF", "#8C6BB1"]
SCALE_RISK = [[0.0, "#2E7D5B"], [0.5, "#E4B363"], [1.0, "#B23A48"]]
TIER = {"High": COLORS["risk"], "Medium": COLORS["warn"], "Low": COLORS["ok"]}

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1280px; }
    [data-testid="stSidebar"] { background: #0F2438; }
    [data-testid="stSidebar"] * { color: #E6EDF4; }
    [data-testid="stSidebar"] .stMarkdown a { color: #F2C879; }
    h1, h2, h3 { color: #12304A; letter-spacing: -0.01em; }
    [data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 14px;
        padding: 14px 16px; box-shadow: 0 8px 20px rgba(15, 23, 42, 0.05);
    }
    [data-testid="stMetricLabel"] p { font-size: 0.78rem; letter-spacing: 0.04em; text-transform: uppercase; color: #6B7280; }
    [data-testid="stMetricValue"] { color: #1F4E79; }
    div[data-testid="stExpander"] { border: 1px solid #E5E7EB; border-radius: 12px; background: #FFFFFF; }
    .nf-note {
        border-left: 4px solid #C9821B; background: #FFF8EC; padding: 0.7rem 0.9rem;
        border-radius: 0 10px 10px 0; color: #5C4210; font-size: 0.88rem;
    }
    .nf-band {
        background: linear-gradient(120deg, #12304A 0%, #1F4E79 55%, #2E6DA4 100%);
        color: #FFFFFF; border-radius: 18px; padding: 22px 26px; margin-bottom: 18px;
        box-shadow: 0 14px 30px rgba(18, 48, 74, 0.22);
    }
    .nf-band h1 { color: #FFFFFF; font-size: 1.62rem; margin: 0 0 4px; }
    .nf-band p { color: #D6E2EF; margin: 0; font-size: 0.92rem; }
    .nf-pill {
        display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.72rem;
        font-weight: 600; letter-spacing: 0.03em;
    }
</style>
"""


def figure(height: int = 360, **layout: Any) -> go.Figure:
    """A plotly figure pre-styled to match the report brand."""
    fig = go.Figure()
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=44, b=10),
        colorway=SEQUENCE,
        font=dict(family="Segoe UI, system-ui, sans-serif", color=COLORS["text"], size=12),
        title=dict(font=dict(size=15, color="#12304A"), x=0.01),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="white",
        paper_bgcolor="white",
        **layout,
    )
    fig.update_xaxes(gridcolor=COLORS["grid"], zeroline=False)
    fig.update_yaxes(gridcolor=COLORS["grid"], zeroline=False)
    return fig


def tier_colors() -> dict[str, str]:
    return {"High": COLORS["risk"], "Medium": COLORS["warn"], "Low": COLORS["ok"]}

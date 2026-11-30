"""Shared visual identity for matplotlib and Plotly.

One palette, one typography scale, one plotly template - so a chart in the
notebook, the static report and the dashboard look like the same product.
"""

from __future__ import annotations

import matplotlib
from cycler import cycler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {
    "primary": "#1F4E79",
    "primary_light": "#4A7BA7",
    "accent": "#E07B39",
    "accent_light": "#F2B279",
    "risk": "#B03A2E",
    "warn": "#D68910",
    "ok": "#2E8B57",
    "neutral": "#6B7280",
    "grid": "#E5E7EB",
    "surface": "#F8FAFC",
    "text": "#111827",
    "muted": "#9CA3AF",
}

SEQUENTIAL = ["#1F4E79", "#2E6DA4", "#4A7BA7", "#6FA3C8", "#9CC3DD", "#C7DEEC", "#E8F1F8"]
RISK_SEQUENCE = ["#2E8B57", "#8FBF6A", "#D68910", "#E07B39", "#B03A2E"]
CATEGORICAL = ["#1F4E79", "#E07B39", "#2E8B57", "#8E5EA2", "#D68910", "#4A7BA7", "#B03A2E", "#6B7280"]

MATPLOTLIB_RC = {
    "figure.dpi": 130,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": COLORS["grid"],
    "axes.labelcolor": COLORS["text"],
    "axes.titlecolor": COLORS["text"],
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": COLORS["grid"],
    "grid.linewidth": 0.8,
    "xtick.color": COLORS["neutral"],
    "ytick.color": COLORS["neutral"],
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "font.family": "DejaVu Sans",
    "axes.prop_cycle": cycler(color=CATEGORICAL),
}

FIG_SIZE = (7.2, 4.0)
FIG_SIZE_WIDE = (11.0, 4.2)
FIG_SIZE_TALL = (7.2, 5.2)


def apply_style() -> None:
    plt.rcParams.update(MATPLOTLIB_RC)


def plotly_template():
    """Return a configured Plotly template (imported lazily to keep CLI fast)."""
    import plotly.graph_objects as go
    import plotly.io as pio

    template = go.layout.Template()
    template.layout = go.Layout(
        colorway=CATEGORICAL,
        font={"family": "Segoe UI, DejaVu Sans, sans-serif", "size": 13, "color": COLORS["text"]},
        title={"font": {"size": 18, "color": COLORS["text"]}, "x": 0.01, "xanchor": "left"},
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin={"l": 56, "r": 24, "t": 64, "b": 48},
        xaxis={"gridcolor": COLORS["grid"], "zeroline": False, "linecolor": COLORS["grid"]},
        yaxis={"gridcolor": COLORS["grid"], "zeroline": False, "linecolor": COLORS["grid"]},
        legend={"orientation": "h", "y": -0.2, "x": 0},
        hoverlabel={"bgcolor": "white", "font": {"color": COLORS["text"]}},
    )
    pio.templates["northfield"] = template
    return "northfield"


def risk_color(value: float, threshold: float = 0.5) -> str:
    if value >= max(threshold, 0.6):
        return COLORS["risk"]
    if value >= threshold * 0.75:
        return COLORS["accent"]
    if value >= threshold * 0.5:
        return COLORS["warn"]
    return COLORS["ok"]

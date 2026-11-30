"""Cohort explorer: where is risk concentrated?"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from aurora.dashboard import components as ui
from aurora.dashboard import data
from aurora.dashboard.theme import COLORS, SCALE_RISK

ui.bootstrap("Cohort explorer")
ui.sidebar()

ui.brand(
    "Cohort Explorer",
    "Slice student-term outcomes by term, faculty, programme level and entry route.",
)

scored = data.score_all()
if scored.empty:
    ui.empty_state("No feature table found.", "aurora run-all --fast")
    st.stop()

view = ui.filter_bar(scored)
if view.empty:
    st.info("No rows match the current filters.")
    st.stop()

ui.kpis(
    [
        {"label": "Student-terms", "value": ui.number(len(view))},
        {"label": "At-risk rate", "value": ui.pct(view["at_risk"].mean())},
        {"label": "Mean predicted risk", "value": ui.pct(view["risk_probability"].mean())},
        {"label": "Flagged", "value": ui.number(int(view["flagged"].sum()))},
        {"label": "Prior GPA (mean)", "value": f"{view['prior_gpa'].mean():.2f}"},
    ]
)

st.write("")

# ---------------------------------------------------------------------------
# Engagement / attainment map
# ---------------------------------------------------------------------------
left, right = st.columns([1.45, 1])

with left:
    sample = view.dropna(subset=["early_mark_mean", "att_mean"])
    if len(sample) > 4000:
        sample = sample.sample(4000, random_state=42)
    scatter = px.scatter(
        sample,
        x="att_mean",
        y="early_mark_mean",
        color=sample["at_risk"].map({0: "On track", 1: "At risk"}),
        color_discrete_map={"On track": COLORS["ok"], "At risk": COLORS["risk"]},
        opacity=0.45,
        size=sample["total_credits"].fillna(12).clip(6, 21),
        size_max=12,
        hover_data={
            "student_id": True,
            "term_name": True,
            "prior_gpa": ":.2f",
            "lms_active_days_mean": ":.1f",
            "at_risk": False,
            "total_credits": False,
        },
        labels={
            "att_mean": "Attendance rate (weeks 1-6)",
            "early_mark_mean": "Mean pre-census mark (%)",
            "color": "Outcome",
        },
        title="Attainment vs attendance at census",
    )
    scatter.update_layout(height=420, legend=dict(orientation="h", y=1.04))
    scatter.update_xaxes(tickformat=".0%")
    st.plotly_chart(scatter, width="stretch")

with right:
    if "faculty" in view.columns:
        faculty = (
            view.groupby("faculty", as_index=False)
            .agg(students=("student_id", "size"), at_risk_rate=("at_risk", "mean"), mean_risk=("risk_probability", "mean"))
            .sort_values("at_risk_rate")
        )
        bars = go.Figure()
        bars.add_trace(
            go.Bar(
                x=faculty["at_risk_rate"],
                y=faculty["faculty"],
                orientation="h",
                marker_color=COLORS["risk"],
                name="Observed",
                hovertemplate="%{y}<br>%{x:.1%} at risk<extra></extra>",
            )
        )
        bars.add_trace(
            go.Scatter(
                x=faculty["mean_risk"],
                y=faculty["faculty"],
                mode="markers",
                marker=dict(symbol="diamond", size=10, color=COLORS["primary"]),
                name="Mean predicted",
                hovertemplate="%{y}<br>%{x:.1%} predicted<extra></extra>",
            )
        )
        bars.update_layout(
            title="At-risk rate by faculty",
            xaxis=dict(tickformat=".0%"),
            height=420,
            legend=dict(orientation="h", y=1.02),
        )
        st.plotly_chart(bars, width="stretch")

# ---------------------------------------------------------------------------
# Distribution + cohort heatmap
# ---------------------------------------------------------------------------
left, right = st.columns(2)

with left:
    marks = view.dropna(subset=["early_mark_mean"]).copy()
    marks["Outcome"] = marks["at_risk"].map({0: "On track", 1: "At risk"})
    violin = px.violin(
        marks,
        x="Outcome",
        y="early_mark_mean",
        color="Outcome",
        color_discrete_map={"On track": COLORS["ok"], "At risk": COLORS["risk"]},
        box=True,
        points=False,
        labels={"early_mark_mean": "Pre-census mark (%)"},
        title="Pre-census attainment by outcome",
    )
    violin.update_layout(height=360, showlegend=False)
    st.plotly_chart(violin, width="stretch")

with right:
    heat_source = view.dropna(subset=["att_mean", "early_mark_mean"]).copy()
    if not heat_source.empty:
        heat_source["Attendance band"] = pd.cut(
            heat_source["att_mean"], [0, 0.6, 0.75, 0.85, 0.95, 1.0],
            labels=["<60%", "60-75%", "75-85%", "85-95%", "95%+"], include_lowest=True,
        )
        heat_source["Mark band"] = pd.cut(
            heat_source["early_mark_mean"], [0, 40, 50, 60, 70, 80, 101],
            labels=["<40", "40-50", "50-60", "60-70", "70-80", "80+"], include_lowest=True,
        )
        grid = (
            heat_source.pivot_table(index="Attendance band", columns="Mark band", values="at_risk", aggfunc="mean", observed=True)
        )
        counts = (
            heat_source.pivot_table(index="Attendance band", columns="Mark band", values="at_risk", aggfunc="size", observed=True)
        )
        matrix = go.Figure(
            go.Heatmap(
                z=grid.values,
                x=[str(column) for column in grid.columns],
                y=[str(index) for index in grid.index],
                colorscale=SCALE_RISK,
                zmin=0,
                zmax=1,
                text=[[f"{value:.0%}" if pd.notna(value) else "—" for value in row] for row in grid.values],
                customdata=counts.values,
                texttemplate="%{text}",
                hovertemplate="Attendance %{y} · Mark %{x}<br>%{z:.1%} at risk (n=%{customdata})<extra></extra>",
                colorbar=dict(title="At risk", tickformat=".0%"),
            )
        )
        matrix.update_layout(
            title="At-risk rate by attendance and attainment band",
            xaxis_title="Pre-census mark band",
            yaxis_title="Attendance band",
            height=360,
        )
        st.plotly_chart(matrix, width="stretch")

# ---------------------------------------------------------------------------
# Equity lens
# ---------------------------------------------------------------------------
st.markdown("### Equity lens")
dimension = st.selectbox(
    "Compare cohorts by",
    [column for column in ("first_generation", "is_international", "has_disability", "scholarship", "entry_mode", "gender") if column in view.columns],
    format_func=lambda name: name.replace("_", " ").title(),
)
table = (
    view.groupby(dimension, as_index=False, dropna=False)
    .agg(students=("student_id", "size"), at_risk_rate=("at_risk", "mean"), mean_risk=("risk_probability", "mean"), flagged=("flagged", "sum"))
)
table["gap_vs_overall"] = table["at_risk_rate"] - view["at_risk"].mean()
table = table.sort_values("at_risk_rate", ascending=False)
table[dimension] = table[dimension].astype(str)

figure = go.Figure()
figure.add_trace(
    go.Bar(
        x=table[dimension],
        y=table["at_risk_rate"],
        marker_color=[
            COLORS["risk"] if gap > 0.03 else COLORS["ok"] if gap < -0.03 else COLORS["primary"]
            for gap in table["gap_vs_overall"]
        ],
        text=[f"{value:.0%}" for value in table["at_risk_rate"]],
        textposition="outside",
        hovertemplate="%{x}<br>%{y:.1%} at risk<extra></extra>",
    )
)
figure.add_hline(
    y=float(view["at_risk"].mean()),
    line_dash="dash",
    line_color=COLORS["muted"],
    annotation_text="Cohort average",
    annotation_position="top left",
)
figure.update_layout(
    title=f"At-risk rate by {dimension.replace('_', ' ')}",
    yaxis=dict(tickformat=".0%", range=[0, min(1, float(table['at_risk_rate'].max()) * 1.35)]),
    height=340,
)
st.plotly_chart(figure, width="stretch")

with st.expander("Show underlying table"):
    display = table.copy()
    display["at_risk_rate"] = (display["at_risk_rate"] * 100).round(1)
    display["mean_risk"] = (display["mean_risk"] * 100).round(1)
    display["gap_vs_overall"] = (display["gap_vs_overall"] * 100).round(1)
    st.dataframe(display, hide_index=True, width="stretch")
    ui.download(table, "cohort_slices.csv")

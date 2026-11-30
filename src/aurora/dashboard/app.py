"""Executive overview of the student-success platform.

Run with ``aurora dashboard`` or ``streamlit run src/aurora/dashboard/app.py``.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from aurora.dashboard import components as ui
from aurora.dashboard import data
from aurora.dashboard.theme import COLORS, SCALE_RISK, TIER

ui.bootstrap("Executive overview")
ui.sidebar()

config = data.get_config()
inventory = data.get_inventory()

ui.brand(
    "Student Success & Retention",
    f"Executive overview · snapshot {config['data']['snapshot_date']} · "
    f"target term {config['model']['test_term']}",
)

if not inventory.features:
    ui.empty_state(
        "The feature table has not been built yet, so there is nothing to show.",
        "aurora run-all --fast",
    )
    st.stop()

scored = data.score_all()
metrics = data.metrics()
current = data.current_term()
term_frame = scored[scored["term_name"] == current]

# ---------------------------------------------------------------------------
# KPI band
# ---------------------------------------------------------------------------
probability = metrics.get("probability", {})
capacity = metrics.get("at_capacity", {})
value = metrics.get("value_at_capacity", {})

actual_rate = float(term_frame["at_risk"].mean()) if len(term_frame) else float("nan")
flagged = int(term_frame["flagged"].sum()) if "flagged" in term_frame else 0
high_tier = int((term_frame.get("risk_tier") == "High").sum())

ui.kpis(
    [
        {"label": "Students in term", "value": ui.number(len(term_frame)),
         "help": f"Student-term records for {current}"},
        {"label": "Observed at-risk rate", "value": ui.pct(actual_rate),
         "help": "Share of students who ended the term at risk"},
        {"label": "Students flagged", "value": ui.number(flagged),
         "help": "Scored above the operating threshold"},
        {"label": "Precision @ capacity", "value": ui.pct(capacity.get("precision_at_capacity")),
         "delta": f"lift {capacity.get('lift_at_capacity', 0):.1f}x" if capacity else None,
         "help": "Of the top-300 flagged, the share who were genuinely at risk"},
        {"label": "PR-AUC (held-out)", "value": f"{probability.get('pr_auc', float('nan')):.3f}",
         "delta": f"{probability.get('pr_auc', 0) - probability.get('base_rate', 0):+.3f} vs base",
         "help": "Area under the precision-recall curve on the future term"},
        {"label": "Net intervention value", "value": ui.money(value.get("net_value")),
         "help": "Retained tuition minus intervention cost at the configured capacity"},
    ]
)

if metrics:
    ui.note(
        f"At the configured capacity of {capacity.get('capacity', 300)} interventions, the model "
        f"catches <b>{ui.pct(capacity.get('recall_at_capacity'))}</b> of at-risk students while "
        f"<b>{ui.pct(capacity.get('precision_at_capacity'))}</b> of flagged students are true positives. "
        f"The estimated net value is <b>{ui.money(value.get('net_value'))}</b> per term under a "
        f"{int(value.get('assumed_uplift', 0.3) * 100)}% retention-uplift assumption."
    )

st.write("")

# ---------------------------------------------------------------------------
# Trend + tier mix
# ---------------------------------------------------------------------------
left, right = st.columns([1.65, 1])

with left:
    trend = (
        scored.groupby("term_name", as_index=False)
        .agg(
            students=("student_id", "size"),
            at_risk_rate=("at_risk", "mean"),
            mean_risk=("risk_probability", "mean"),
            flagged=("flagged", "sum"),
        )
        .assign(term=lambda frame: pd.Categorical(frame["term_name"], data.term_order(), ordered=True))
        .sort_values("term")
    )
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=trend["term_name"].astype(str),
            y=trend["flagged"],
            name="Students flagged",
            marker_color=COLORS["primary_light"],
            yaxis="y2",
            hovertemplate="%{x}<br>%{y:,} flagged<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=trend["term_name"].astype(str),
            y=trend["at_risk_rate"],
            name="Observed at-risk rate",
            mode="lines+markers",
            line=dict(color=COLORS["risk"], width=3),
            marker=dict(size=8),
            hovertemplate="%{x}<br>%{y:.1%} at risk<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=trend["term_name"].astype(str),
            y=trend["mean_risk"],
            name="Mean predicted risk",
            mode="lines+markers",
            line=dict(color=COLORS["accent"], width=2, dash="dot"),
            hovertemplate="%{x}<br>%{y:.1%} mean risk<extra></extra>",
        )
    )
    figure.update_layout(
        title="Risk and flag volume by term",
        yaxis=dict(title="At-risk rate", tickformat=".0%", range=[0, max(0.35, float(trend["at_risk_rate"].max()) * 1.25)]),
        yaxis2=dict(title="Flagged students", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=-0.18),
        height=380,
    )
    st.plotly_chart(figure, width="stretch")

with right:
    if "risk_tier" in term_frame:
        tiers = (
            term_frame["risk_tier"].value_counts().rename_axis("tier").reset_index(name="students")
        )
        tiers["order"] = tiers["tier"].map({"High": 0, "Medium": 1, "Low": 2}).fillna(3)
        tiers = tiers.sort_values("order")
        donut = px.pie(
            tiers,
            names="tier",
            values="students",
            hole=0.62,
            color="tier",
            color_discrete_map=TIER,
        )
        donut.update_traces(textinfo="percent", hovertemplate="%{label}: %{value:,} students<extra></extra>")
        donut.update_layout(
            title=f"Risk mix in {current}",
            height=380,
            showlegend=True,
            legend=dict(orientation="h", y=-0.05),
            annotations=[
                dict(
                    text=f"{high_tier:,}<br><span style='font-size:11px'>high tier</span>",
                    x=0.5, y=0.5, showarrow=False, font=dict(size=20, color=COLORS["risk"]),
                )
            ],
        )
        st.plotly_chart(donut, width="stretch")

# ---------------------------------------------------------------------------
# Faculty heat + drivers
# ---------------------------------------------------------------------------
left, right = st.columns([1.25, 1])

with left:
    if "faculty" in scored.columns:
        faculty = (
            scored.groupby(["faculty", "term_name"], as_index=False)
            .agg(students=("student_id", "size"), at_risk_rate=("at_risk", "mean"), mean_risk=("risk_probability", "mean"))
        )
        pivot = faculty.pivot(index="faculty", columns="term_name", values="at_risk_rate")
        pivot = pivot.reindex(columns=[t for t in data.term_order() if t in pivot.columns])
        heat = go.Figure(
            go.Heatmap(
                z=pivot.values,
                x=pivot.columns.astype(str),
                y=pivot.index,
                colorscale=SCALE_RISK,
                zmin=0,
                zmax=max(0.35, float(pivot.max().max()) if pivot.size else 0.35),
                text=[[f"{value:.0%}" for value in row] for row in pivot.fillna(0).values],
                texttemplate="%{text}",
                colorbar=dict(title="At risk", tickformat=".0%"),
                hovertemplate="%{y} · %{x}<br>%{z:.1%} at risk<extra></extra>",
            )
        )
        heat.update_layout(title="At-risk rate by faculty and term", height=380)
        st.plotly_chart(heat, width="stretch")

with right:
    importance = data.feature_importance()
    if not importance.empty:
        top = importance.head(12).sort_values("importance_mean")
        bars = go.Figure(
            go.Bar(
                x=top["importance_mean"],
                y=top["feature"].str.replace("_", " "),
                orientation="h",
                marker_color=COLORS["primary"],
                error_x=dict(type="data", array=top.get("importance_std"), color=COLORS["muted"]),
                hovertemplate="%{y}<br>%{x:.4f} PR-AUC drop<extra></extra>",
            )
        )
        bars.update_layout(title="What moves the model", xaxis_title="Permutation importance (PR-AUC drop)", height=380)
        st.plotly_chart(bars, width="stretch")
    else:
        st.info("Train the model to populate feature importance.")

# ---------------------------------------------------------------------------
# Value bridge + navigation
# ---------------------------------------------------------------------------
st.markdown("### Intervention economics")
left, middle, right = st.columns(3)
with left:
    st.metric("Intervention cost", ui.money(value.get("intervention_cost")))
with middle:
    st.metric("Retained tuition (estimated)", ui.money(value.get("retained_tuition")))
with right:
    st.metric("Return on intervention", f"{value.get('roi', 0):.2f}x" if value else "—")

st.caption(
    "Assumption: " + str(value.get("assumption", "n/a")) + ". This is a planning estimate, not a causal effect."
)

with st.expander("ℹ️ How this platform is organised", expanded=False):
    st.markdown(
        """
| Page | Question it answers |
| --- | --- |
| **Cohort Explorer** | Which students and programmes are struggling, and where? |
| **Risk Watchlist** | Who should an advisor contact this week, and why? |
| **Model Performance** | Can we trust the scores, and how do we choose a threshold? |
| **Data Quality** | Was the data clean enough to base decisions on? |
| **Feature Explorer** | What signals feed the model and how were they built? |

Every number is computed from a reproducible pipeline: a seeded warehouse
simulation → REST ingestion → 161 quality checks → cleaning → EDA → feature
engineering at census week → temporal model training → dashboard.
"""
    )

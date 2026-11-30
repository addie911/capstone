"""Feature explorer: the signals behind the risk score."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from aurora.dashboard import components as ui
from aurora.dashboard import data
from aurora.dashboard.theme import COLORS

ui.bootstrap("Feature explorer")
ui.sidebar()

ui.brand(
    "Feature Explorer",
    "What the model sees at census week: construction, distribution and signal strength.",
)

frame = data.features()
summary = data.feature_summary()
if frame.empty or summary.empty:
    ui.empty_state("Feature artefacts are missing.", "aurora features")
    st.stop()

importance = data.feature_importance()
bundle = data.model_bundle()
contract_features = bundle.feature_columns if bundle is not None else summary["feature"].tolist()

groups = summary["group"].value_counts().rename_axis("group").reset_index(name="features")
ui.kpis(
    [
        {"label": "Model features", "value": ui.number(len(contract_features))},
        {"label": "Feature groups", "value": ui.number(len(groups))},
        {"label": "Categorical", "value": ui.number(int((summary["type"] == "categorical").sum()))},
        {"label": "Student-terms", "value": ui.number(len(frame))},
        {"label": "Highest missing rate", "value": ui.pct(summary["missing_rate"].max())},
    ]
)

st.write("")

# ---------------------------------------------------------------------------
# Group overview
# ---------------------------------------------------------------------------
left, right = st.columns([1, 1.3])
with left:
    bars = go.Figure(
        go.Bar(
            x=groups["features"],
            y=groups["group"].str.replace("_", " "),
            orientation="h",
            marker_color=COLORS["primary"],
            text=groups["features"],
            textposition="outside",
        )
    )
    bars.update_layout(title="Features by group", height=380, xaxis_title="Count")
    st.plotly_chart(bars, width="stretch")

with right:
    table = summary[["group", "feature", "type", "missing_rate", "unique", "mean", "std"]].copy()
    table["missing_rate"] = (table["missing_rate"] * 100).round(1)
    table = table.rename(
        columns={
            "group": "Group", "feature": "Feature", "type": "Type",
            "missing_rate": "% missing", "unique": "Unique", "mean": "Mean", "std": "Std",
        }
    )
    st.dataframe(table, hide_index=True, width="stretch", height=380)

# ---------------------------------------------------------------------------
# Single-feature inspector
# ---------------------------------------------------------------------------
st.markdown("### Inspect one feature")
numeric_features = summary.loc[summary["type"] == "numeric", "feature"].tolist()
categorical_features = summary.loc[summary["type"] == "categorical", "feature"].tolist()

column = st.selectbox(
    "Feature",
    sorted(summary["feature"].tolist()),
    index=sorted(summary["feature"].tolist()).index("early_mark_mean") if "early_mark_mean" in summary["feature"].tolist() else 0,
)
row = summary[summary["feature"] == column].iloc[0]
st.caption(
    f"**Group:** {row['group']} · **Type:** {row['type']} · **Missing:** {row['missing_rate']:.1%} · "
    f"**Unique values:** {int(row['unique']):,}"
)

left, right = st.columns([1.4, 1])
with left:
    if column in numeric_features:
        plot_frame = frame[[column, "at_risk"]].dropna().copy()
        plot_frame["Outcome"] = plot_frame["at_risk"].map({0: "On track", 1: "At risk"})
        if plot_frame[column].nunique() <= 20:
            grouped = plot_frame.groupby(["Outcome", column], as_index=False).size()
            figure = px.bar(
                grouped, x=column, y="size", color="Outcome", barmode="group",
                color_discrete_map={"On track": COLORS["ok"], "At risk": COLORS["risk"]},
                labels={"size": "Students"}, title=f"{column.replace('_', ' ')} by outcome",
            )
        else:
            figure = px.histogram(
                plot_frame, x=column, color="Outcome", nbins=40, barmode="overlay", opacity=0.7,
                histnorm="percent",
                color_discrete_map={"On track": COLORS["ok"], "At risk": COLORS["risk"]},
                labels={"percent": "% of group"}, title=f"{column.replace('_', ' ')} by outcome",
            )
    else:
        plot_frame = frame[[column, "at_risk"]].dropna().copy()
        plot_frame["Outcome"] = plot_frame["at_risk"].map({0: "On track", 1: "At risk"})
        rates = (
            plot_frame.groupby([column, "Outcome"], as_index=False)
            .size()
            .pivot(index=column, columns="Outcome", values="size")
            .fillna(0)
        )
        rates["share at risk"] = rates.get("At risk", 0) / rates.sum(axis=1).replace(0, np.nan)
        rates = rates.sort_values("share at risk", ascending=False).head(15).reset_index()
        figure = px.bar(
            rates, x=column, y="share at risk",
            labels={"share at risk": "At-risk rate"}, title=f"At-risk rate by {column}",
        )
        figure.update_yaxes(tickformat=".0%")
    figure.update_layout(height=400, legend=dict(orientation="h", y=1.04))
    st.plotly_chart(figure, width="stretch")

with right:
    if column in numeric_features:
        quartiles = frame.groupby("at_risk")[column].describe(percentiles=[0.25, 0.5, 0.75]).round(2)
        quartiles.index = ["On track", "At risk"]
        st.dataframe(quartiles, width="stretch")
        st.caption("Descriptive statistics split by the realised outcome.")
    else:
        counts = frame.groupby(column)["at_risk"].agg(["size", "mean"]).sort_values("mean", ascending=False)
        counts = counts.rename(columns={"size": "students", "mean": "at-risk rate"}).round(3)
        st.dataframe(counts, width="stretch", height=380)

# ---------------------------------------------------------------------------
# Correlation + signal ranking
# ---------------------------------------------------------------------------
st.markdown("### Correlation structure and signal ranking")
left, right = st.columns([1.2, 1])

with left:
    top_numeric = (
        importance[importance["feature"].isin(numeric_features)]["feature"].head(14).tolist()
        if not importance.empty
        else numeric_features[:14]
    )
    if top_numeric:
        matrix = frame[top_numeric].apply(pd.to_numeric, errors="coerce").corr()
        heat = go.Figure(
            go.Heatmap(
                z=matrix.values,
                x=[name.replace("_", " ") for name in matrix.columns],
                y=[name.replace("_", " ") for name in matrix.index],
                colorscale="RdBu", zmin=-1, zmax=1,
                colorbar=dict(title="r"),
                hovertemplate="%{y} · %{x}<br>r = %{z:.2f}<extra></extra>",
            )
        )
        heat.update_layout(title="Correlation among the strongest features", height=460)
        heat.update_xaxes(tickangle=40, tickfont=dict(size=9))
        heat.update_yaxes(tickfont=dict(size=9))
        st.plotly_chart(heat, width="stretch")
    else:
        st.info("No numeric features available.")

with right:
    if not importance.empty:
        top = importance.head(18).sort_values("importance_mean")
        ranking = go.Figure(
            go.Bar(
                x=top["importance_mean"],
                y=top["feature"].str.replace("_", " "),
                orientation="h",
                marker_color=[
                    COLORS["accent"] if feature in ("prior_gpa", "early_mark_mean", "att_mean") else COLORS["primary"]
                    for feature in top["feature"]
                ],
                hovertemplate="%{y}<br>%{x:.4f}<extra></extra>",
            )
        )
        ranking.update_layout(
            title="Permutation importance (holding a feature constant)",
            xaxis_title="PR-AUC drop", height=460,
        )
        st.plotly_chart(ranking, width="stretch")
    else:
        st.info("Train the model to rank features by importance.")

# ---------------------------------------------------------------------------
# Data dictionary
# ---------------------------------------------------------------------------
with st.expander("📖 Data dictionary"):
    dictionary = data.feature_dictionary()
    if dictionary.empty:
        st.info("Data dictionary not found.")
    else:
        query = st.text_input("Search columns or descriptions", placeholder="attendance")
        view = dictionary
        if query:
            mask = (
                dictionary["column"].str.contains(query, case=False, na=False)
                | dictionary["description"].str.contains(query, case=False, na=False)
            )
            view = dictionary[mask]
        st.dataframe(view, hide_index=True, width="stretch", height=420)

st.markdown("### Leakage guard")
ui.note(
    "Features are frozen at census week 6 (day 42). Current-term assessments after week 6, "
    "term GPA, credits earned, withdrawals and the <code>at_risk</code> label itself are "
    "<b>forbidden</b> and asserted absent at build time. Prior-term GPA is allowed because it "
    "was known before the term began. This is what makes the score useful: it must be computable "
    "while there is still time to intervene."
)

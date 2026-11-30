"""Model performance, calibration, threshold and fairness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from aurora.dashboard import components as ui
from aurora.dashboard import data
from aurora.dashboard.theme import COLORS

ui.bootstrap("Model performance")
ui.sidebar()

ui.brand(
    "Model Performance",
    "Temporal holdout evaluation: how well the risk score ranks next term's at-risk students.",
)

metrics = data.metrics()
if not metrics:
    ui.empty_state("No metrics yet — train the model first.", "aurora train")
    st.stop()

probability = metrics.get("probability", {})
at_threshold = metrics.get("at_threshold", {})
capacity = metrics.get("at_capacity", {})
value = metrics.get("value_at_capacity", {})
training = metrics.get("training", {})
threshold = float(metrics.get("threshold", 0.5))

ui.kpis(
    [
        {"label": "PR-AUC", "value": f"{probability.get('pr_auc', float('nan')):.3f}",
         "delta": f"{probability.get('pr_auc', 0) - probability.get('base_rate', 0):+.3f} over base",
         "help": "Primary metric for an imbalanced flagging task"},
        {"label": "ROC-AUC", "value": f"{probability.get('roc_auc', float('nan')):.3f}"},
        {"label": "Brier", "value": f"{probability.get('brier', float('nan')):.4f}",
         "help": "Mean squared error of the probabilities; lower is better"},
        {"label": "KS statistic", "value": f"{probability.get('ks', float('nan')):.3f}"},
        {"label": "Calibration error", "value": f"{metrics.get('calibration_error', float('nan')):.3f}"},
        {"label": "Operating threshold", "value": f"{threshold:.2f}"},
    ]
)

decision = training.get("algorithm", "model")
st.caption(
    f"Selected **{decision}** from {training.get('candidates', '—')} candidates on the "
    f"{metrics.get('test_term', '')} holdout ({metrics.get('rows', 0):,} student-terms, "
    f"{ui.pct(metrics.get('base_rate'))} base rate). Features are frozen at census week "
    f"{training.get('census_week', 6)}; the term's outcomes never enter the model."
)

st.write("")

# ---------------------------------------------------------------------------
# Leaderboard
# ---------------------------------------------------------------------------
st.markdown("### Candidate comparison (validation term)")
leaderboard = data.leaderboard()
if not leaderboard.empty:
    styled = leaderboard.copy()
    for column in ("pr_auc", "roc_auc", "brier", "log_loss"):
        if column in styled:
            styled[column] = styled[column].astype(float).round(4)
    st.dataframe(
        styled,
        hide_index=True,
        width="stretch",
        column_config={
            "model": st.column_config.TextColumn("Model"),
            "resampling": st.column_config.TextColumn("Imbalance handling"),
            "fit_seconds": st.column_config.NumberColumn("Fit (s)", format="%.2f"),
        },
    )
    st.caption(
        "SMOTE variants were tested rather than assumed to help; the best PR-AUC wins. "
        "The winner is then calibrated (if it improves Brier without hurting ranking) and "
        "refit on train + validation before the single test evaluation."
    )
else:
    st.info("Leaderboard not found.")

# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------
figures = data.get_paths()["figures"]
left, right = st.columns(2)
with left:
    roc = figures / "model_roc_pr.png"
    if roc.exists():
        st.image(str(roc), caption="ROC and precision-recall on the future term", width="stretch")
    else:
        st.info("ROC/PR figure missing.")
with right:
    calibration = figures / "model_calibration.png"
    if calibration.exists():
        st.image(str(calibration), caption="Calibration: predicted vs observed at-risk rate", width="stretch")
    else:
        st.info("Calibration figure missing.")

# ---------------------------------------------------------------------------
# Interactive threshold explorer
# ---------------------------------------------------------------------------
st.markdown("### Choose an operating threshold")
predictions = data.test_predictions()
if not predictions.empty and {"risk_probability", "at_risk"} <= set(predictions.columns):
    from aurora.models.metrics import threshold_metrics

    y = predictions["at_risk"].astype(int).to_numpy()
    p = predictions["risk_probability"].to_numpy()
    chosen = st.slider(
        "Decision threshold",
        min_value=0.05,
        max_value=0.90,
        value=round(threshold, 2),
        step=0.01,
        help="Flag any student whose predicted risk is at or above this value.",
    )
    live = threshold_metrics(y, p, chosen)
    columns = st.columns(5)
    columns[0].metric("Precision", ui.pct(live["precision"]))
    columns[1].metric("Recall", ui.pct(live["recall"]))
    columns[2].metric("F2 score", f"{live['f2']:.3f}")
    columns[3].metric("Flag rate", ui.pct(live["alert_rate"]))
    columns[4].metric("Lift", f"{live['lift']:.2f}x")

    analysis = data.threshold_analysis()
    if not analysis.empty:
        curve = go.Figure()
        for column, colour, name in (("precision", COLORS["primary"], "Precision"),
                                     ("recall", COLORS["risk"], "Recall"),
                                     ("f2", COLORS["ok"], "F2")):
            curve.add_trace(go.Scatter(x=analysis["threshold"], y=analysis[column], mode="lines+markers",
                                       name=name, line=dict(color=colour, width=2)))
        curve.add_vline(x=chosen, line_dash="dash", line_color=COLORS["text"],
                        annotation_text=f"selected {chosen:.2f}", annotation_position="top right")
        curve.update_layout(title="Precision / recall trade-off on the validation term",
                            xaxis_title="Threshold", yaxis=dict(tickformat=".0%", range=[0, 1]), height=340)
        st.plotly_chart(curve, width="stretch")

    left, right = st.columns(2)
    with left:
        confusion = go.Figure(
            go.Heatmap(
                z=[[live["tn"], live["fp"]], [live["fn"], live["tp"]]],
                x=["Predicted on track", "Predicted at risk"],
                y=["Actual on track", "Actual at risk"],
                colorscale=[[0, "#EEF4FA"], [1, COLORS["primary"]]],
                text=[[f"{live['tn']:,}", f"{live['fp']:,}"], [f"{live['fn']:,}", f"{live['tp']:,}"]],
                texttemplate="%{text}",
                showscale=False,
                hovertemplate="%{y} · %{x}<br>%{z:,} students<extra></extra>",
            )
        )
        confusion.update_layout(title=f"Confusion matrix at threshold {chosen:.2f}", height=320)
        st.plotly_chart(confusion, width="stretch")
    with right:
        deciles = pd.DataFrame(metrics.get("deciles", []))
        if not deciles.empty:
            lift = go.Figure(
                go.Bar(
                    x=deciles["decile"].astype(str),
                    y=deciles["precision"],
                    marker_color=COLORS["primary"],
                    name="Precision by decile",
                    hovertemplate="Decile %{x}<br>%{y:.1%} at risk<extra></extra>",
                )
            )
            lift.add_trace(
                go.Scatter(
                    x=deciles["decile"].astype(str),
                    y=deciles["cumulative_recall"],
                    mode="lines+markers",
                    name="Cumulative recall",
                    yaxis="y2",
                    line=dict(color=COLORS["accent"], width=2),
                )
            )
            lift.update_layout(
                title="Risk deciles: concentration of true positives",
                yaxis=dict(tickformat=".0%", title="At-risk rate"),
                yaxis2=dict(overlaying="y", side="right", tickformat=".0%", title="Cumulative recall", showgrid=False),
                legend=dict(orientation="h", y=1.02),
                height=320,
            )
            st.plotly_chart(lift, width="stretch")

# ---------------------------------------------------------------------------
# Capacity policy and fairness
# ---------------------------------------------------------------------------
st.markdown("### Capacity-based policy")
capacity = metrics.get("at_capacity", {})
value = metrics.get("value_at_capacity", {})
left, middle, right = st.columns(3)
with left:
    st.metric("Capacity", ui.number(capacity.get("capacity")))
    st.metric("Precision at capacity", ui.pct(capacity.get("precision_at_capacity")))
with middle:
    st.metric("Recall at capacity", ui.pct(capacity.get("recall_at_capacity")))
    st.metric("Lift at capacity", f"{capacity.get('lift_at_capacity', 0):.2f}x")
with right:
    st.metric("Intervention cost", ui.money(value.get("intervention_cost")))
    st.metric("Net value", ui.money(value.get("net_value")))

st.caption(
    "A fixed capacity mirrors reality: advisors can only act on a bounded caseload. "
    f"Assumption on file: {value.get('assumption', 'n/a')}."
)

slices = data.slice_performance()
if not slices.empty:
    st.markdown("### Fairness monitor")
    dimension = st.selectbox(
        "Slice dimension",
        sorted(slices["dimension"].unique()),
        format_func=lambda name: name.replace("_", " ").title(),
    )
    subset = slices[slices["dimension"] == dimension].sort_values("recall")
    compare = go.Figure()
    compare.add_trace(go.Bar(x=subset["value"], y=subset["precision"], name="Precision",
                             marker_color=COLORS["primary"]))
    compare.add_trace(go.Bar(x=subset["value"], y=subset["recall"], name="Recall",
                             marker_color=COLORS["accent"]))
    compare.add_trace(go.Scatter(x=subset["value"], y=subset["base_rate"], name="Base rate",
                                 mode="markers", marker=dict(symbol="diamond", size=11, color=COLORS["risk"])))
    compare.update_layout(barmode="group", title=f"Performance by {dimension.replace('_', ' ')}",
                          yaxis=dict(tickformat=".0%", range=[0, 1]), height=360,
                          legend=dict(orientation="h", y=1.04))
    st.plotly_chart(compare, width="stretch")

    gaps = metrics.get("fairness_gaps", {})
    if gaps:
        rows = [
            {"dimension": name.replace("_", " "), "recall gap": stats["recall_gap"],
             "precision gap": stats["precision_gap"], "flag-rate gap": stats["flag_rate_gap"],
             "weakest slice": stats["worst_recall_slice"]}
            for name, stats in gaps.items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "Gaps are max-minus-min across slice values. Large recall gaps mean a group is "
            "systematically under-flagged and warrants a review before deployment."
        )
    ui.download(slices, "slice_performance.csv", "⬇️ Download slice report")

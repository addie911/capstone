"""Risk watchlist and advisor drill-down."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from aurora.dashboard import components as ui
from aurora.dashboard import data
from aurora.dashboard.theme import COLORS, TIER

ui.bootstrap("Risk watchlist")
ui.sidebar()

ui.brand(
    "Risk Watchlist",
    "Rank students by predicted risk, filter to an advisor caseload, and explain each score.",
)

scored = data.score_all()
if scored.empty:
    ui.empty_state("No scored feature table found.", "aurora run-all --fast")
    st.stop()

config = data.get_config()
capacity = int(config["model"]["capacity_per_term"])

# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
terms = [term for term in data.term_order() if term in set(scored["term_name"])]
controls = st.columns([1.1, 1.3, 1.3, 1.2])
with controls[0]:
    term = st.selectbox("Term", terms, index=len(terms) - 1)
view = scored[scored["term_name"] == term].copy()

with controls[1]:
    tiers = st.multiselect("Risk tier", ["High", "Medium", "Low"], default=["High", "Medium"])
if tiers:
    view = view[view["risk_tier"].isin(tiers)]

with controls[2]:
    if "faculty" in view.columns:
        faculties = sorted(view["faculty"].dropna().astype(str).unique())
        chosen = st.multiselect("Faculty", faculties)
        if chosen:
            view = view[view["faculty"].astype(str).isin(chosen)]

with controls[3]:
    search = st.text_input("Student ID contains", placeholder="NSU-2025")

if search:
    view = view[view["student_id"].astype(str).str.contains(search, case=False, na=False)]

if view.empty:
    st.info("No students match the filters.")
    st.stop()

view = view.sort_values("risk_probability", ascending=False)

ui.kpis(
    [
        {"label": "Students in view", "value": ui.number(len(view))},
        {"label": "High tier", "value": ui.number(int((view["risk_tier"] == "High").sum()))},
        {"label": "Average risk", "value": ui.pct(view["risk_probability"].mean())},
        {"label": "Planned capacity", "value": ui.number(capacity)},
        {"label": "Share of capacity", "value": ui.pct(min(1.0, len(view) / capacity) if capacity else 0)},
    ]
)

st.write("")

# ---------------------------------------------------------------------------
# Watchlist table
# ---------------------------------------------------------------------------
display_columns = {
    "student_id": "Student",
    "program_id": "Programme",
    "faculty": "Faculty",
    "risk_probability": "Risk",
    "risk_tier": "Tier",
    "early_mark_mean": "Pre-census mark",
    "att_mean": "Attendance",
    "lms_active_days_mean": "LMS days/wk",
    "prior_gpa": "Prior GPA",
    "advising_count": "Advising",
    "balance_ratio": "Unpaid share",
    "flagged": "Flagged",
    "at_risk": "Realised outcome",
}
available = {key: label for key, label in display_columns.items() if key in view.columns}

st.markdown("### Caseload")
show_outcome = st.toggle(
    "Show realised outcome (synthetic label — for grading only)", value=False
)
hidden = [] if show_outcome else ["at_risk"]
table = view[[column for column in available if column not in hidden]].rename(columns=available)
st.dataframe(
    table.head(400),
    hide_index=True,
    width="stretch",
    height=430,
    column_config={
        "Risk": st.column_config.ProgressColumn("Risk", format="%.1f%%", min_value=0, max_value=1),
        "Pre-census mark": st.column_config.NumberColumn(format="%.1f"),
        "Attendance": st.column_config.NumberColumn(format="%.0f%%"),
        "LMS days/wk": st.column_config.NumberColumn(format="%.1f"),
        "Prior GPA": st.column_config.NumberColumn(format="%.2f"),
        "Unpaid share": st.column_config.NumberColumn(format="%.0f%%"),
    },
)
ui.download(view, f"watchlist_{term}.csv", "⬇️ Download full watchlist")

st.caption(
    f"Showing the {min(len(view), 400)} highest-risk students of {len(view):,} in scope. "
    "In production the realised outcome column would not exist; it is included here so the "
    "ranking can be audited against the synthetic ground truth."
)

# ---------------------------------------------------------------------------
# Drill-down
# ---------------------------------------------------------------------------
st.markdown("### Student drill-down")
options = view["student_id"].astype(str).head(300).tolist()
selected = st.selectbox("Choose a student", options, index=0)
row = view[view["student_id"].astype(str) == selected].iloc[0]

left, middle, right = st.columns([1.05, 1.1, 1.5])
with left:
    st.markdown(
        f"#### {selected}  \n"
        f"{ui.tier_badge(str(row['risk_tier']))} &nbsp; risk **{ui.pct(row['risk_probability'])}**",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
- **Term**: {row.get('term_name', '—')}
- **Programme**: {row.get('program_id', '—')}
- **Faculty**: {row.get('faculty', '—')}
- **Level**: {row.get('program_level', '—')}
- **Prior GPA**: {row.get('prior_gpa', float('nan')):.2f}
- **First generation**: {'yes' if row.get('first_generation') == 1 else 'no'}
- **International**: {'yes' if row.get('is_international') == 1 else 'no'}
"""
    )
with middle:
    st.markdown("##### Early-warning signals")
    signals = {
        "Pre-census mark": float(row.get("early_mark_mean", np.nan)),
        "Attendance": float(row.get("att_mean", np.nan)) * 100,
        "LMS days/week": float(row.get("lms_active_days_mean", np.nan)),
        "Completion": float(row.get("early_completion", np.nan)) * 100,
        "Unpaid share": float(row.get("balance_ratio", np.nan)) * 100,
    }
    for label, value in signals.items():
        if np.isnan(value):
            continue
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;border-bottom:1px solid #E5E7EB;"
            f"padding:4px 0;font-size:0.9rem'><span>{label}</span><b>{value:,.1f}</b></div>",
            unsafe_allow_html=True,
        )

with right:
    st.markdown("##### Why this score?")
    bundle = data.model_bundle()
    if bundle is None:
        st.info("Register a model to enable local explanations.")
    else:
        reference = scored[[column for column in bundle.feature_columns if column in scored.columns]]
        features = [column for column in bundle.feature_columns if column in scored.columns]
        baseline_row = row[features].to_frame().T
        with st.spinner("Explaining score..."):
            base = float(bundle.pipeline.predict_proba(baseline_row)[0, 1])
            variants = []
            labels = []
            for feature in features:
                variant = baseline_row.copy()
                column = reference[feature]
                if pd.api.types.is_numeric_dtype(column) and column.notna().any():
                    variant[feature] = float(column.median())
                else:
                    mode = column.dropna().astype(str).mode()
                    variant[feature] = mode.iloc[0] if not mode.empty else variant[feature].iloc[0]
                variants.append(variant)
                labels.append(feature)
            batch = pd.concat(variants, ignore_index=True)
            shifted = bundle.pipeline.predict_proba(batch)[:, 1]
        deltas = pd.DataFrame(
            {"feature": labels, "delta": base - shifted}
        ).sort_values("delta", key=lambda series: series.abs(), ascending=False).head(8)
        deltas = deltas.iloc[::-1]
        drivers = go.Figure(
            go.Bar(
                x=deltas["delta"],
                y=deltas["feature"].str.replace("_", " "),
                orientation="h",
                marker_color=[COLORS["risk"] if value > 0 else COLORS["ok"] for value in deltas["delta"]],
                hovertemplate="%{y}<br>%{x:+.3f} risk<extra></extra>",
            )
        )
        drivers.update_layout(
            height=300,
            margin=dict(l=6, r=10, t=10, b=10),
            xaxis_title="Risk added vs cohort-typical value",
            showlegend=False,
        )
        st.plotly_chart(drivers, width="stretch")
        st.caption(
            "Each bar shows how much the predicted risk would fall if that feature took the "
            "cohort median/mode. Positive bars are the student's main risk drivers."
        )

# ---------------------------------------------------------------------------
# Priority queue for the term
# ---------------------------------------------------------------------------
st.markdown("### Priority queue")
queue = view.head(capacity).copy()
if not queue.empty:
    left, right = st.columns([1, 1])
    with left:
        programme = (
            queue.groupby("program_id", as_index=False).size().sort_values("size", ascending=False).head(10)
        )
        bars = go.Figure(
            go.Bar(
                x=programme["size"],
                y=programme["program_id"],
                orientation="h",
                marker_color=COLORS["accent"],
                hovertemplate="%{y}<br>%{x} students<extra></extra>",
            )
        )
        bars.update_layout(title="Interventions by programme", height=340, yaxis=dict(autorange="reversed"))
        st.plotly_chart(bars, width="stretch")
    with right:
        if "advising_count" in queue.columns:
            bins = pd.cut(queue["advising_count"].fillna(0), [-0.1, 0.5, 1.5, 2.5, 10], labels=["0", "1", "2", "3+"])
            mix = bins.value_counts().rename_axis("contacts").reset_index(name="students").sort_values("contacts")
            bar = go.Figure(
                go.Bar(
                    x=mix["contacts"].astype(str),
                    y=mix["students"],
                    marker_color=COLORS["primary"],
                    text=mix["students"],
                    textposition="outside",
                )
            )
            bar.update_layout(
                title="Pre-census advising contacts among priority students",
                xaxis_title="Contacts",
                height=340,
            )
            st.plotly_chart(bar, width="stretch")

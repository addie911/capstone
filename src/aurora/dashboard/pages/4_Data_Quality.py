"""Data quality scorecard, failing checks and the cleaning audit trail."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from aurora.dashboard import components as ui
from aurora.dashboard import data
from aurora.dashboard.theme import COLORS

ui.bootstrap("Data quality")
ui.sidebar()

ui.brand(
    "Data Quality",
    "Every table is measured against a declared contract before and after cleaning.",
)

raw = data.quality("raw")
clean = data.quality("clean")
if not raw:
    ui.empty_state("No quality report found.", "aurora quality")
    st.stop()

raw_score = float(raw.get("quality_score", 0))
clean_score = float(clean.get("quality_score", 0))
raw_counts = raw.get("status_counts", {})
clean_counts = clean.get("status_counts", {})

ui.kpis(
    [
        {"label": "Checks executed", "value": ui.number(raw.get("total_checks"))},
        {"label": "Raw score", "value": f"{raw_score:.1f}/100",
         "delta": f"{clean_score - raw_score:+.1f} after cleaning"},
        {"label": "Rows quality (raw)", "value": ui.pct(raw.get("row_quality", 0) / 100)},
        {"label": "Failing checks (raw)", "value": ui.number(raw_counts.get("fail", 0))},
        {"label": "Failing checks (clean)", "value": ui.number(clean_counts.get("fail", 0))},
    ]
)

st.caption(
    f"Snapshot {raw.get('snapshot_date')} · {raw.get('total_checks')} checks across "
    f"{len(raw.get('row_counts', {}))} tables. A check passes, warns or fails based on the "
    "severity-weighted share of offending rows; the score aggregates those outcomes."
)

st.write("")

# ---------------------------------------------------------------------------
# Dimension scores
# ---------------------------------------------------------------------------
left, right = st.columns([1.5, 1])
with left:
    dimensions = raw.get("dimension_scores", {})
    clean_dimensions = clean.get("dimension_scores", {})
    frame = pd.DataFrame(
        {"dimension": list(dimensions), "raw": [dimensions[key] for key in dimensions],
         "clean": [clean_dimensions.get(key, 0) for key in dimensions]}
    ).sort_values("raw")
    comparison = go.Figure()
    comparison.add_trace(go.Bar(x=frame["raw"], y=frame["dimension"], orientation="h",
                                name="Raw", marker_color=COLORS["warn"]))
    comparison.add_trace(go.Bar(x=frame["clean"], y=frame["dimension"], orientation="h",
                                name="Cleaned", marker_color=COLORS["ok"]))
    comparison.add_vline(x=95, line_dash="dot", line_color=COLORS["muted"],
                         annotation_text="95 target", annotation_position="top right")
    comparison.update_layout(title="Quality score by dimension", barmode="group",
                             xaxis=dict(range=[0, 108], title="Score"), height=380,
                             legend=dict(orientation="h", y=1.02))
    st.plotly_chart(comparison, width="stretch")

with right:
    breakdown = go.Figure(
        go.Bar(
            x=["Pass", "Warn", "Fail"],
            y=[raw_counts.get("pass", 0), raw_counts.get("warn", 0), raw_counts.get("fail", 0)],
            marker_color=[COLORS["ok"], COLORS["warn"], COLORS["risk"]],
            text=[raw_counts.get("pass", 0), raw_counts.get("warn", 0), raw_counts.get("fail", 0)],
            textposition="outside",
        )
    )
    breakdown.update_layout(title="Raw check outcomes", height=380, showlegend=False)
    st.plotly_chart(breakdown, width="stretch")

# ---------------------------------------------------------------------------
# Failing checks (raw)
# ---------------------------------------------------------------------------
st.markdown("### Failing checks in the raw extract")
results = pd.DataFrame(raw.get("results", []))
if results.empty:
    st.info("No check results embedded in the report.")
else:
    failing = results[results["status"] == "fail"].copy()
    dimension_filter = st.multiselect(
        "Filter by dimension", sorted(failing["dimension"].unique()), default=[]
    )
    if dimension_filter:
        failing = failing[failing["dimension"].isin(dimension_filter)]
    table = failing[["table", "column", "dimension", "severity", "description", "rows_failed", "fail_rate"]].copy()
    table["fail_rate"] = (table["fail_rate"] * 100).round(1)
    table = table.rename(
        columns={
            "table": "Table",
            "column": "Column",
            "dimension": "Dimension",
            "severity": "Severity",
            "description": "Check",
            "rows_failed": "Rows failing",
            "fail_rate": "% failing",
        }
    ).sort_values(["Table", "Column"])
    st.dataframe(table, hide_index=True, width="stretch", height=340)
    st.caption(
        "These are exactly the issues the cleaning stage repairs or quarantines. The same "
        "checks are re-run after cleaning, where the score is expected to reach 100."
    )

    with st.expander("Show a sample of offending values"):
        check_id = st.selectbox("Check", sorted(failing["check_id"].unique()))
        record = failing[failing["check_id"] == check_id].iloc[0]
        st.write(record["description"])
        sample = record.get("sample") or []
        if sample:
            st.json(sample)
        else:
            st.caption("No sample values captured for this check.")
        st.json(record.get("details") or {})

# ---------------------------------------------------------------------------
# Cleaning audit
# ---------------------------------------------------------------------------
st.markdown("### Cleaning audit trail")
actions = data.cleaning_actions()
if actions.empty:
    st.info("No cleaning actions recorded.")
else:
    total_rows = int(actions["rows_affected"].sum()) if "rows_affected" in actions else 0
    st.markdown(
        f"**{len(actions)} distinct actions** repaired **{total_rows:,} rows**. "
        "Every action is logged with the table, rule and row count so a reviewer can "
        "replay the transformation."
    )
    st.dataframe(actions, hide_index=True, width="stretch", height=360)
    ui.download(actions, "cleaning_actions.csv", "⬇️ Download cleaning log")

with st.expander("What the cleaning stage does"):
    st.markdown(
        """
1. **Schema enforcement** — every column cast to its contracted dtype.
2. **Deduplication** — students, enrolments, assessments and attendance keyed on their
   natural keys; the most complete record wins.
3. **Referential repair** — orphan assessments are quarantined, not silently dropped.
4. **Range and domain rules** — scores capped to 0–100, GPA to 0–4, attendance to 0–1.
5. **Date sanity** — future or impossible dates nulled, then flagged.
6. **Quarantine** — rows that cannot be repaired are written to a quarantine table with
   the failing rule, never deleted without a trace.

Cleaning is intentionally conservative: it repairs what has an unambiguous correct
value and quarantines the rest, so downstream counts stay auditable.
"""
    )

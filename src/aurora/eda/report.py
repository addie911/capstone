"""Render the EDA profile into figures and a standalone HTML report."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pandas as pd

from aurora.eda import plots
from aurora.eda.profile import (
    build_profile,
    cohort_risk_rates,
    correlation_matrix,
    label_reasons,
    missingness,
    target_balance,
    top_correlations,
)
from aurora.io import write_json

NUMERIC_COLUMNS = [
    "prior_gpa",
    "age_at_entry",
    "attendance_rate",
    "active_days",
    "video_minutes",
    "resource_views",
    "score",
    "days_late",
    "tuition_due",
    "amount_paid",
    "days_late_payment",
    "term_gpa",
]


def _data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _table_html(frame: pd.DataFrame, columns: list[str] | None = None, limit: int = 30) -> str:
    if frame is None or frame.empty:
        return "<p class='empty'>No data available.</p>"
    view = frame if columns is None else frame[[c for c in columns if c in frame.columns]]
    view = view.head(limit)
    header = "".join(f"<th>{column}</th>" for column in view.columns)
    body = []
    for row in view.itertuples(index=False):
        cells = "".join(f"<td>{_format(value)}</td>" for value in row)
        body.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _format(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    if isinstance(value, float):
        return f"{value:,.4f}".rstrip("0").rstrip(".")
    return str(value)


def generate_eda(
    tables: dict[str, pd.DataFrame],
    config: dict[str, Any],
    *,
    figures_dir: str | Path,
    reports_dir: str | Path,
) -> dict[str, Any]:
    """Generate the EDA profile, PNG figures and an HTML report."""
    figures_dir = Path(figures_dir)
    reports = Path(reports_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    terms = list(config["data"]["terms"])

    outcomes = tables["term_outcomes"]
    students = tables["students"]
    programs = tables["programs"]

    figures: dict[str, Path] = {}
    figures["target_by_term"] = plots.plot_target_by_term(outcomes, terms, figures_dir / "target_by_term.png")
    figures["label_reasons"] = plots.plot_label_reasons(outcomes, figures_dir / "label_reasons.png")
    figures["gpa_distribution"] = plots.plot_gpa_distribution(outcomes, figures_dir / "gpa_distribution.png")
    figures["attendance_vs_risk"] = plots.plot_attendance_vs_risk(
        tables["attendance"], outcomes, figures_dir / "attendance_vs_risk.png"
    )
    figures["weekly_trend"] = plots.plot_weekly_trend(
        tables["attendance"], outcomes, figures_dir / "weekly_trend.png"
    )
    figures["lms_vs_risk"] = plots.plot_lms_vs_risk(tables["lms_events"], outcomes, figures_dir / "lms_vs_risk.png")
    figures["assessment_vs_risk"] = plots.plot_assessment_vs_risk(
        tables["assessments"], tables["enrolments"], outcomes, figures_dir / "assessment_vs_risk.png"
    )
    figures["finance_vs_risk"] = plots.plot_finance_vs_risk(
        tables["finance"], outcomes, figures_dir / "finance_vs_risk.png"
    )
    figures["advising_vs_risk"] = plots.plot_advising_vs_risk(
        tables["advising_sessions"], outcomes, figures_dir / "advising_vs_risk.png"
    )
    figures["engagement_scatter"] = plots.plot_engagement_scatter(
        tables["attendance"], tables["lms_events"], outcomes, figures_dir / "engagement_scatter.png"
    )

    missing = missingness(tables)
    figures["missingness"] = plots.plot_missingness(missing, figures_dir / "missingness.png")

    program_risk = cohort_risk_rates(outcomes, students, programs, "program")
    figures["program_risk"] = plots.plot_program_risk(program_risk, figures_dir / "program_risk.png")

    wide = outcomes.merge(
        tables["attendance"].groupby(["student_id", "term_name"], as_index=False)["attendance_rate"].mean(),
        on=["student_id", "term_name"],
        how="left",
    ).merge(
        tables["lms_events"].groupby(["student_id", "term_name"], as_index=False)["active_days"].mean(),
        on=["student_id", "term_name"],
        how="left",
    )
    matrix = correlation_matrix(wide, ["term_gpa", "attendance_rate", "active_days"])
    profile = build_profile(tables, config)
    profile["correlation"] = {
        "table": "term_outcomes x attendance x lms",
        "matrix": matrix.to_dict(),
        "top_pairs": top_correlations(matrix),
    }
    figures["correlation"] = plots.plot_correlation_heatmap(matrix, figures_dir / "correlation.png")

    balance = target_balance(outcomes, terms)
    reasons = label_reasons(outcomes)
    profile["figures"] = {name: str(path.relative_to(reports.parent.parent)) for name, path in figures.items()}
    write_json(profile, reports / "eda_profile.json")

    cards = "".join(
        f"<div class='card'><span>{row.term}</span><strong>{row.rate:.1%}</strong><small>{row.students:,} student-terms</small></div>"
        for row in balance.itertuples()
    )
    sections = [
        ("Outcome balance", "target_by_term", "At-risk prevalence is stable across terms, which keeps the temporal test meaningful."),
        ("Label composition", "label_reasons", "Low GPA dominates; withdrawal is a smaller but distinct signal."),
        ("GPA separation", "gpa_distribution", "The label is not a proxy for a single threshold: both distributions overlap."),
        ("Attendance", "attendance_vs_risk", "At-risk students attend materially less, and the gap widens after census."),
        ("Weekly attendance", "weekly_trend", "The divergence is visible before the week-6 prediction cutoff."),
        ("LMS engagement", "lms_vs_risk", "Digital engagement adds signal beyond the register."),
        ("Pre-census marks", "assessment_vs_risk", "Early assessment performance is the strongest single behavioural signal."),
        ("Finance", "finance_vs_risk", "Outstanding balances are elevated but not deterministic for at-risk students."),
        ("Advising", "advising_vs_risk", "Contact intensity rises with risk, so it must be interpreted as a response, not a cause."),
        ("Joint engagement", "engagement_scatter", "Attendance and LMS activity jointly separate outcomes."),
        ("Missingness", "missingness", "Missingness is concentrated in optional operational fields."),
        ("Programme variation", "program_risk", "Risk varies by programme, which motivates programme-level monitoring."),
        ("Correlations", "correlation", "Correlations are modest: no single feature explains the label."),
    ]
    body = []
    for title, key, caption in sections:
        body.append(
            f"<section><h2>{title}</h2><p class='caption'>{caption}</p>"
            f"<img src='{_data_uri(figures[key])}' alt='{title}'/></section>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Northfield University - Exploratory Data Analysis</title>
<style>
:root {{ --ink:#111827; --muted:#6B7280; --line:#E5E7EB; --brand:#1F4E79; --accent:#E07B39; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:'Segoe UI',system-ui,sans-serif; color:var(--ink); background:#F8FAFC; }}
header {{ background:linear-gradient(120deg,#1F4E79,#2E6DA4); color:white; padding:48px 8vw 36px; }}
header h1 {{ margin:0 0 6px; font-size:2rem; letter-spacing:-0.02em; }}
header p {{ margin:0; opacity:.85; }}
main {{ max-width:1100px; margin:0 auto; padding:32px 24px 80px; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:14px; margin:-52px 0 40px; }}
.card {{ background:white; border:1px solid var(--line); border-radius:14px; padding:18px; box-shadow:0 10px 24px rgba(15,23,42,.06); }}
.card span {{ font-size:.75rem; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; }}
.card strong {{ display:block; font-size:1.8rem; color:var(--brand); margin:6px 0 2px; }}
.card small {{ color:var(--muted); }}
section {{ background:white; border:1px solid var(--line); border-radius:16px; padding:22px 22px 10px; margin:22px 0; }}
section h2 {{ margin:0 0 4px; font-size:1.15rem; color:var(--brand); }}
.caption {{ margin:0 0 14px; color:var(--muted); font-size:.92rem; }}
img {{ max-width:100%; border-radius:10px; }}
table {{ border-collapse:collapse; width:100%; font-size:.82rem; margin:12px 0 18px; }}
th {{ text-align:left; background:#F1F5F9; padding:8px 10px; border-bottom:1px solid var(--line); }}
td {{ padding:7px 10px; border-bottom:1px solid var(--line); }}
.empty {{ color:var(--muted); }}
footer {{ text-align:center; color:var(--muted); font-size:.8rem; padding:24px; }}
</style></head>
<body>
<header>
  <h1>Exploratory Data Analysis</h1>
  <p>Northfield University - Student Success &amp; Retention Platform &middot; snapshot {config["data"]["snapshot_date"]}</p>
</header>
<main>
  <div class="cards">{cards}</div>
  <section><h2>Target balance by term</h2>{_table_html(balance)}</section>
  <section><h2>Label reasons</h2>{_table_html(reasons)}</section>
  <section><h2>Top correlations</h2>{_table_html(pd.DataFrame(profile["correlation"]["top_pairs"]))}</section>
  {"".join(body)}
  <section><h2>Missing values</h2>{_table_html(missing)}</section>
  <footer>Generated by <code>aurora.eda</code> &middot; deterministic seed {config["project"]["seed"]}</footer>
</main></body></html>"""
    html_path = reports / "eda_report.html"
    html_path.write_text(html, encoding="utf-8")
    return {
        "profile": profile,
        "figures": {name: str(path) for name, path in figures.items()},
        "report": str(html_path),
        "json": str(reports / "eda_profile.json"),
    }

"""Render the quality scorecard into charts and a standalone HTML report."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from aurora.io import write_json
from aurora.quality.checks import QualityReport
from aurora.viz.style import COLORS, FIG_SIZE_WIDE, apply_style


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _dimension_chart(report: QualityReport, path: Path) -> Path:
    apply_style()
    scores = report.dimension_scores
    fig, ax = plt.subplots(figsize=FIG_SIZE_WIDE)
    labels = list(scores)
    values = [scores[label] for label in labels]
    colors = [COLORS["ok"] if value >= 95 else COLORS["warn"] if value >= 80 else COLORS["risk"] for value in values]
    bars = ax.bar(labels, values, color=colors)
    for bar, value in zip(bars, values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.0f}", ha="center", fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_title("Quality score by dimension")
    ax.set_ylabel("Score (0-100)")
    ax.tick_params(axis="x", rotation=18)
    return _save(fig, path)


def _status_chart(report: QualityReport, path: Path) -> Path:
    apply_style()
    counts = report.status_counts
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    labels = ["Pass", "Warn", "Fail"]
    values = [counts.get("pass", 0), counts.get("warn", 0), counts.get("fail", 0)]
    colors = [COLORS["ok"], COLORS["warn"], COLORS["risk"]]
    wedges, texts, autotexts = ax.pie(values, labels=labels, colors=colors, autopct="%1.0f%%",
                                      startangle=90, wedgeprops={"width": 0.42})
    for text in autotexts:
        text.set_color("white")
        text.set_fontsize(9)
    ax.set_title("Check outcomes")
    return _save(fig, path)


def _table(frame: pd.DataFrame, limit: int = 40) -> str:
    if frame.empty:
        return "<p class='empty'>No rows.</p>"
    view = frame.head(limit)
    header = "".join(f"<th>{column}</th>" for column in view.columns)
    rows = []
    for row in view.itertuples(index=False):
        cells = "".join(f"<td>{_fmt(value)}</td>" for value in row)
        rows.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:,.4f}".rstrip("0").rstrip(".")
    text = str(value)
    return text if len(text) <= 160 else text[:157] + "..."


def generate_quality_report(report: QualityReport, *, figures_dir: str | Path, reports_dir: str | Path, label: str = "raw") -> dict[str, str]:
    figures = Path(figures_dir)
    reports = Path(reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    dimension_png = _dimension_chart(report, figures / f"quality_dimensions_{label}.png")
    status_png = _status_chart(report, figures / f"quality_status_{label}.png")

    results = pd.DataFrame([result.to_dict() for result in report.results])
    failing = results[results["status"] == "fail"].copy()
    warnings = results[results["status"] == "warn"].copy()
    if "details" in results.columns:
        results = results.drop(columns=["details"])
        failing = failing.drop(columns=["details"])
        warnings = warnings.drop(columns=["details"])

    payload = report.to_dict()
    write_json(payload, reports / f"quality_report_{label}.json")

    cards = "".join(
        f"<div class='card'><span>{name}</span><strong>{value:.1f}</strong></div>"
        for name, value in report.dimension_scores.items()
    )
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Data Quality Scorecard - {label}</title>
<style>
:root {{ --ink:#111827; --muted:#6B7280; --line:#E5E7EB; --brand:#1F4E79; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:'Segoe UI',system-ui,sans-serif; color:var(--ink); background:#F8FAFC; }}
header {{ background:linear-gradient(120deg,#1F4E79,#2E6DA4); color:#fff; padding:44px 8vw 30px; }}
header h1 {{ margin:0 0 6px; font-size:1.9rem; }}
main {{ max-width:1100px; margin:0 auto; padding:28px 24px 80px; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin:-46px 0 30px; }}
.card {{ background:#fff; border:1px solid var(--line); border-radius:14px; padding:16px; box-shadow:0 10px 24px rgba(15,23,42,.06); }}
.card span {{ font-size:.72rem; text-transform:uppercase; letter-spacing:.07em; color:var(--muted); }}
.card strong {{ display:block; font-size:1.7rem; color:var(--brand); margin-top:4px; }}
section {{ background:#fff; border:1px solid var(--line); border-radius:16px; padding:20px; margin:20px 0; }}
h2 {{ color:var(--brand); font-size:1.12rem; margin:0 0 10px; }}
img {{ max-width:100%; border-radius:10px; }}
.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
table {{ border-collapse:collapse; width:100%; font-size:.78rem; }}
th {{ background:#F1F5F9; text-align:left; padding:8px; border-bottom:1px solid var(--line); }}
td {{ padding:6px 8px; border-bottom:1px solid var(--line); }}
.empty {{ color:var(--muted); }}
footer {{ text-align:center; color:var(--muted); font-size:.8rem; padding:24px; }}
@media(max-width:760px) {{ .grid {{ grid-template-columns:1fr; }} }}
</style></head><body>
<header>
  <h1>Data Quality Scorecard</h1>
  <p>Northfield University &middot; {label} layer &middot; snapshot {report.snapshot_date}
     &middot; {report.total_checks} checks &middot; score {report.score:.1f}/100</p>
</header>
<main>
  <div class="kpis">{cards}</div>
  <section><h2>Overview</h2><div class="grid">
    <img src="{_data_uri(dimension_png)}" alt="dimension scores"/>
    <img src="{_data_uri(status_png)}" alt="status counts"/>
  </div></section>
  <section><h2>Failing checks ({len(failing)})</h2>{_table(failing)}</section>
  <section><h2>Warnings ({len(warnings)})</h2>{_table(warnings)}</section>
  <section><h2>All checks</h2>{_table(results, limit=300)}</section>
  <footer>Generated by <code>aurora.quality</code></footer>
</main></body></html>"""
    html_path = reports / f"quality_report_{label}.html"
    html_path.write_text(html, encoding="utf-8")
    return {
        "html": str(html_path),
        "json": str(reports / f"quality_report_{label}.json"),
        "dimensions_png": str(dimension_png),
        "status_png": str(status_png),
    }

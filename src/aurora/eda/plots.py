"""EDA charts rendered to PNG for the report, notebooks and dashboard exports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from aurora.quality.checks import parse_numeric
from aurora.viz.style import COLORS, FIG_SIZE, FIG_SIZE_TALL, FIG_SIZE_WIDE, RISK_SEQUENCE, apply_style


def _save(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _footer(fig: plt.Figure, note: str = "Northfield University - Office of Student Success") -> None:
    fig.text(0.99, 0.01, note, ha="right", va="bottom", fontsize=7, color=COLORS["muted"])


def plot_target_by_term(outcomes: pd.DataFrame, terms: list[str], path: str | Path) -> Path:
    apply_style()
    frame = outcomes.copy()
    frame["at_risk"] = parse_numeric(frame["at_risk"])
    rates = [float(frame.loc[frame["term_name"] == term, "at_risk"].mean()) for term in terms]
    counts = [int((frame["term_name"] == term).sum()) for term in terms]

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    bars = ax.bar(terms, rates, color=COLORS["primary"], width=0.6)
    ax.axhline(np.mean(rates), color=COLORS["accent"], linestyle="--", linewidth=1.2, label="Cohort average")
    for bar, rate, count in zip(bars, rates, counts, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, rate + 0.004, f"{rate:.1%}\n(n={count:,})", ha="center", fontsize=8)
    ax.set_ylim(0, max(rates) * 1.35)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("At-risk rate by term")
    ax.set_ylabel("Share of student-terms flagged")
    ax.legend(loc="upper left")
    _footer(fig)
    return _save(fig, path)


def plot_label_reasons(outcomes: pd.DataFrame, path: str | Path) -> Path:
    apply_style()
    counts = outcomes["label_reason"].astype(str).value_counts()
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    colors = [COLORS["risk"] if "low" in label or "withdraw" in label else COLORS["ok"] for label in counts.index]
    ax.barh(counts.index[::-1], counts.values[::-1], color=colors[::-1])
    for y, value in enumerate(counts.values[::-1]):
        ax.text(value, y, f" {value:,}", va="center", fontsize=8)
    ax.set_title("Why students are labelled at risk")
    ax.set_xlabel("Student-terms")
    _footer(fig)
    return _save(fig, path)


def plot_gpa_distribution(outcomes: pd.DataFrame, path: str | Path) -> Path:
    apply_style()
    frame = outcomes.copy()
    frame["term_gpa"] = parse_numeric(frame["term_gpa"])
    frame["at_risk"] = parse_numeric(frame["at_risk"]).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    bins = np.linspace(0, 4, 33)
    ax.hist(frame.loc[frame["at_risk"] == 0, "term_gpa"], bins=bins, color=COLORS["ok"], alpha=0.75, label="On track")
    ax.hist(frame.loc[frame["at_risk"] == 1, "term_gpa"], bins=bins, color=COLORS["risk"], alpha=0.8, label="At risk")
    ax.axvline(2.0, color=COLORS["text"], linestyle="--", linewidth=1)
    ax.text(2.03, ax.get_ylim()[1] * 0.9, "2.0 threshold", fontsize=8, color=COLORS["text"])
    ax.set_title("Term GPA distribution by outcome")
    ax.set_xlabel("Term GPA (4.0 scale)")
    ax.set_ylabel("Student-terms")
    ax.legend()
    _footer(fig)
    return _save(fig, path)


def _merge_outcomes(frame: pd.DataFrame, outcomes: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    keys = ["student_id", "term_name"]
    labels = outcomes[keys + ["at_risk"]].copy()
    labels["at_risk"] = parse_numeric(labels["at_risk"]).fillna(0).astype(int)
    merged = frame.merge(labels, on=keys, how="inner")
    return merged


def plot_attendance_vs_risk(attendance: pd.DataFrame, outcomes: pd.DataFrame, path: str | Path) -> Path:
    apply_style()
    weekly = attendance.copy()
    weekly["attendance_rate"] = parse_numeric(weekly["attendance_rate"])
    merged = _merge_outcomes(weekly, outcomes, ["attendance_rate"])
    per_student = merged.groupby(["student_id", "term_name", "at_risk"], as_index=False)["attendance_rate"].mean()

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    groups = [per_student.loc[per_student["at_risk"] == label, "attendance_rate"].dropna() for label in (0, 1)]
    parts = ax.violinplot(groups, showmeans=False, showmedians=True, widths=0.7)
    for body, color in zip(parts["bodies"], [COLORS["ok"], COLORS["risk"]], strict=False):
        body.set_facecolor(color)
        body.set_alpha(0.65)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["On track", "At risk"])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Attendance rate by outcome")
    ax.set_ylabel("Mean weekly attendance")
    _footer(fig)
    return _save(fig, path)


def plot_weekly_trend(attendance: pd.DataFrame, outcomes: pd.DataFrame, path: str | Path) -> Path:
    apply_style()
    merged = _merge_outcomes(attendance, outcomes, ["attendance_rate"])
    merged["attendance_rate"] = parse_numeric(merged["attendance_rate"])
    trend = merged.groupby(["week", "at_risk"], as_index=False)["attendance_rate"].mean()

    fig, ax = plt.subplots(figsize=FIG_SIZE_WIDE)
    for label, color, name in [(0, COLORS["ok"], "On track"), (1, COLORS["risk"], "At risk")]:
        subset = trend[trend["at_risk"] == label]
        ax.plot(subset["week"], subset["attendance_rate"], marker="o", markersize=3, color=color, label=name)
    ax.axvline(6, color=COLORS["accent"], linestyle="--", linewidth=1.2)
    ax.text(6.2, ax.get_ylim()[0] + 0.01, "Census (week 6)", fontsize=8, color=COLORS["accent"])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Weekly attendance diverges before the census date")
    ax.set_xlabel("Teaching week")
    ax.set_ylabel("Mean attendance")
    ax.legend()
    _footer(fig)
    return _save(fig, path)


def plot_lms_vs_risk(lms: pd.DataFrame, outcomes: pd.DataFrame, path: str | Path) -> Path:
    apply_style()
    merged = _merge_outcomes(lms, outcomes, ["active_days"])
    merged["active_days"] = parse_numeric(merged["active_days"])
    per_student = merged.groupby(["student_id", "term_name", "at_risk"], as_index=False)["active_days"].mean()

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    groups = [per_student.loc[per_student["at_risk"] == label, "active_days"].dropna() for label in (0, 1)]
    ax.boxplot(groups, tick_labels=["On track", "At risk"], patch_artist=True, widths=0.55,
               boxprops={"facecolor": COLORS["primary_light"], "alpha": 0.75},
               medianprops={"color": COLORS["text"]})
    ax.set_title("LMS active days per week by outcome")
    ax.set_ylabel("Active days per week (0-7)")
    _footer(fig)
    return _save(fig, path)


def plot_correlation_heatmap(matrix: pd.DataFrame, path: str | Path) -> Path:
    apply_style()
    matrix = matrix.copy()
    fig, ax = plt.subplots(figsize=FIG_SIZE_TALL)
    image = ax.imshow(matrix.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index, fontsize=8)
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            value = matrix.values[i, j]
            if not np.isnan(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(value) > 0.55 else COLORS["text"])
    ax.grid(False)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Correlation between operational indicators")
    _footer(fig)
    return _save(fig, path)


def plot_missingness(missing: pd.DataFrame, path: str | Path, limit: int = 18) -> Path:
    apply_style()
    frame = missing.head(limit).iloc[::-1]
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    labels = [f"{row.table}.{row.column}" for row in frame.itertuples()]
    ax.barh(labels, frame["null_rate"], color=COLORS["accent"])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Missing values by field (top fields)")
    ax.set_xlabel("Null rate")
    _footer(fig)
    return _save(fig, path)


def plot_program_risk(cohort: pd.DataFrame, path: str | Path, limit: int = 10) -> Path:
    apply_style()
    frame = cohort.head(limit).iloc[::-1]
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.barh(frame.iloc[:, 0].astype(str), frame["rate"], color=COLORS["primary"])
    for y, value in enumerate(frame["rate"]):
        ax.text(value + 0.002, y, f"{value:.1%}", va="center", fontsize=8)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("At-risk rate by programme")
    ax.set_xlabel("Share of student-terms flagged")
    _footer(fig)
    return _save(fig, path)


def plot_finance_vs_risk(finance: pd.DataFrame, outcomes: pd.DataFrame, path: str | Path) -> Path:
    apply_style()
    frame = finance.copy()
    payable = (parse_numeric(frame["tuition_due"]) - parse_numeric(frame["scholarship_amount"])).clip(lower=1)
    frame["balance_ratio"] = ((payable - parse_numeric(frame["amount_paid"])) / payable).clip(lower=0, upper=1)
    merged = _merge_outcomes(frame, outcomes, ["balance_ratio"])
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    groups = [merged.loc[merged["at_risk"] == label, "balance_ratio"].dropna() for label in (0, 1)]
    ax.boxplot(groups, tick_labels=["On track", "At risk"], patch_artist=True, widths=0.55,
               boxprops={"facecolor": COLORS["accent_light"], "alpha": 0.8},
               medianprops={"color": COLORS["text"]})
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Outstanding tuition balance by outcome")
    ax.set_ylabel("Unpaid share of payable tuition")
    _footer(fig)
    return _save(fig, path)


def plot_advising_vs_risk(advising: pd.DataFrame, outcomes: pd.DataFrame, path: str | Path) -> Path:
    apply_style()
    counts = advising.groupby(["student_id", "term_name"]).size().rename("contacts").reset_index()
    merged = _merge_outcomes(counts, outcomes, ["contacts"])
    per_outcome = merged.groupby("at_risk")["contacts"].mean()
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    labels = ["On track", "At risk"]
    values = [per_outcome.get(0, 0.0), per_outcome.get(1, 0.0)]
    bars = ax.bar(labels, values, color=[COLORS["ok"], COLORS["risk"]], width=0.5)
    for bar, value in zip(bars, values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.2f}", ha="center", fontsize=9)
    ax.set_title("Advising contacts per student-term")
    ax.set_ylabel("Mean contacts")
    _footer(fig)
    return _save(fig, path)


def plot_assessment_vs_risk(
    assessments: pd.DataFrame, enrolments: pd.DataFrame, outcomes: pd.DataFrame, path: str | Path
) -> Path:
    apply_style()
    frame = assessments.merge(enrolments[["enrolment_id", "student_id", "term_name"]], on="enrolment_id", how="left")
    frame["pct"] = (parse_numeric(frame["score"]) / parse_numeric(frame["max_score"]) * 100).clip(0, 100)
    early = frame[frame["week"] <= 6].dropna(subset=["pct"])
    merged = _merge_outcomes(early, outcomes, ["pct"])
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    groups = [merged.loc[merged["at_risk"] == label, "pct"].dropna() for label in (0, 1)]
    ax.boxplot(groups, tick_labels=["On track", "At risk"], patch_artist=True, widths=0.55,
               boxprops={"facecolor": COLORS["primary_light"], "alpha": 0.75},
               medianprops={"color": COLORS["text"]})
    ax.set_title("Pre-census assessment marks by outcome")
    ax.set_ylabel("Assessment mark (%)")
    _footer(fig)
    return _save(fig, path)


def plot_engagement_scatter(attendance: pd.DataFrame, lms: pd.DataFrame, outcomes: pd.DataFrame, path: str | Path) -> Path:
    apply_style()
    att = attendance.groupby(["student_id", "term_name"], as_index=False)["attendance_rate"].mean()
    lms_mean = lms.groupby(["student_id", "term_name"], as_index=False)["active_days"].mean()
    merged = att.merge(lms_mean, on=["student_id", "term_name"], how="inner")
    merged = _merge_outcomes(merged, outcomes, ["attendance_rate", "active_days"])
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    for label, color in [(0, COLORS["ok"]), (1, COLORS["risk"])]:
        subset = merged[merged["at_risk"] == label]
        ax.scatter(subset["attendance_rate"], subset["active_days"], s=8, alpha=0.35, color=color,
                   label="On track" if label == 0 else "At risk")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Attendance and LMS engagement separate the outcome")
    ax.set_xlabel("Mean attendance rate")
    ax.set_ylabel("Mean active LMS days per week")
    ax.legend(markerscale=3)
    _footer(fig)
    return _save(fig, path)

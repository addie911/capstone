"""Exploratory data analysis: profiling, statistics and evidence charts.

The EDA layer is intentionally split from the feature builder. EDA answers
"what does the warehouse look like?" and produces the figures the report and
dashboard need; the feature builder answers "what can the model legitimately
know at the census date?".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from aurora.quality.checks import parse_datetime, parse_numeric


@dataclass
class ColumnProfile:
    table: str
    column: str
    dtype: str
    non_null: int
    nulls: int
    null_rate: float
    unique: int
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    top_values: list[dict[str, Any]] = field(default_factory=list)
    example: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "table": self.table,
            "column": self.column,
            "dtype": self.dtype,
            "non_null": int(self.non_null),
            "nulls": int(self.nulls),
            "null_rate": round(float(self.null_rate), 5),
            "unique": int(self.unique),
            "min": _safe(self.minimum),
            "max": _safe(self.maximum),
            "mean": _safe(self.mean),
            "median": _safe(self.median),
            "std": _safe(self.std),
            "top_values": self.top_values,
            "example": self.example,
        }


def _safe(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(number) or np.isinf(number):
        return None
    return round(number, 6)


def profile_column(table: str, column: str, series: pd.Series) -> ColumnProfile:
    non_null = int(series.notna().sum())
    nulls = int(series.isna().sum())
    unique = int(series.nunique(dropna=True))
    numeric = parse_numeric(series) if series.dtype == object or pd.api.types.is_numeric_dtype(series) else None
    profile = ColumnProfile(
        table=table,
        column=column,
        dtype=str(series.dtype),
        non_null=non_null,
        nulls=nulls,
        null_rate=(nulls / len(series)) if len(series) else 0.0,
        unique=unique,
    )
    if numeric is not None and numeric.notna().any():
        profile.minimum = float(numeric.min())
        profile.maximum = float(numeric.max())
        profile.mean = float(numeric.mean())
        profile.median = float(numeric.median())
        profile.std = float(numeric.std(ddof=0))
    if unique <= 25:
        counts = series.dropna().astype(str).value_counts().head(10)
        profile.top_values = [
            {"value": str(index), "count": int(count), "share": round(float(count) / len(series), 4)}
            for index, count in counts.items()
        ]
    elif non_null:
        profile.example = str(series.dropna().iloc[0])[:120]
    return profile


def profile_table(table: str, frame: pd.DataFrame) -> dict[str, Any]:
    columns = [profile_column(table, str(column), frame[column]) for column in frame.columns]
    duplicates = int(frame.duplicated().sum())
    return {
        "table": table,
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "memory_mb": round(float(frame.memory_usage(deep=True).sum()) / 1e6, 3),
        "duplicate_rows": duplicates,
        "null_cells": int(frame.isna().sum().sum()),
        "null_rate": round(float(frame.isna().sum().sum()) / max(frame.size, 1), 5),
        "column_profiles": [column.to_dict() for column in columns],
    }


def target_balance(outcomes: pd.DataFrame, terms: list[str]) -> pd.DataFrame:
    frame = outcomes.copy()
    frame["at_risk"] = parse_numeric(frame["at_risk"])
    rows = []
    for term in terms + ["All terms"]:
        subset = frame if term == "All terms" else frame[frame["term_name"] == term]
        if subset.empty:
            continue
        positive = int((subset["at_risk"] == 1).sum())
        rows.append(
            {
                "term": term,
                "students": int(len(subset)),
                "at_risk": positive,
                "rate": round(positive / len(subset), 4),
                "mean_gpa": round(float(parse_numeric(subset["term_gpa"]).mean()), 3),
            }
        )
    return pd.DataFrame(rows)


def label_reasons(outcomes: pd.DataFrame) -> pd.DataFrame:
    counts = outcomes["label_reason"].astype(str).value_counts().rename_axis("reason").reset_index(name="count")
    counts["share"] = (counts["count"] / counts["count"].sum()).round(4)
    return counts


def numeric_summary(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for table, frame in tables.items():
        for column in frame.columns:
            values = parse_numeric(frame[column])
            if values is None or values.notna().sum() < 10:
                continue
            if str(frame[column].dtype) == "object" and values.nunique() > max(50, len(frame) * 0.5):
                continue
            rows.append(
                {
                    "table": table,
                    "column": str(column),
                    "count": int(values.notna().sum()),
                    "missing": int(values.isna().sum()),
                    "mean": round(float(values.mean()), 4),
                    "std": round(float(values.std(ddof=0)), 4),
                    "min": round(float(values.min()), 4),
                    "p25": round(float(values.quantile(0.25)), 4),
                    "median": round(float(values.median()), 4),
                    "p75": round(float(values.quantile(0.75)), 4),
                    "max": round(float(values.max()), 4),
                    "skew": round(float(values.skew()), 4),
                }
            )
    return pd.DataFrame(rows)


def correlation_matrix(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    available = [column for column in columns if column in frame.columns]
    if len(available) < 2:
        return pd.DataFrame()
    numeric = frame[available].apply(parse_numeric)
    return numeric.corr(numeric_only=True).round(4)


def top_correlations(matrix: pd.DataFrame, limit: int = 15) -> list[dict[str, Any]]:
    if matrix.empty:
        return []
    pairs: list[dict[str, Any]] = []
    columns = list(matrix.columns)
    for i, left in enumerate(columns):
        for right in columns[i + 1 :]:
            value = matrix.loc[left, right]
            if pd.isna(value):
                continue
            pairs.append({"left": str(left), "right": str(right), "correlation": round(float(value), 4)})
    pairs.sort(key=lambda row: abs(row["correlation"]), reverse=True)
    return pairs[:limit]


def missingness(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for table, frame in tables.items():
        for column in frame.columns:
            nulls = int(frame[column].isna().sum())
            if nulls:
                rows.append(
                    {
                        "table": table,
                        "column": str(column),
                        "nulls": nulls,
                        "null_rate": round(nulls / len(frame), 5),
                    }
                )
    if not rows:
        return pd.DataFrame(columns=["table", "column", "nulls", "null_rate"])
    return pd.DataFrame(rows).sort_values("null_rate", ascending=False).reset_index(drop=True)


def cohort_risk_rates(
    outcomes: pd.DataFrame, students: pd.DataFrame, programs: pd.DataFrame, dimension: str
) -> pd.DataFrame:
    merged = outcomes.merge(students, on="student_id", how="left")
    if dimension == "program":
        merged = merged.merge(programs[["program_id", "program_name", "faculty"]], on="program_id", how="left")
        key = "program_name"
    else:
        key = dimension
    merged["at_risk"] = parse_numeric(merged["at_risk"])
    grouped = (
        merged.dropna(subset=[key])
        .groupby(key, as_index=False)
        .agg(students=("student_id", "count"), at_risk=("at_risk", "sum"))
    )
    grouped["rate"] = (grouped["at_risk"] / grouped["students"]).round(4)
    return grouped.sort_values("rate", ascending=False).reset_index(drop=True)


def build_profile(tables: dict[str, pd.DataFrame], config: dict[str, Any]) -> dict[str, Any]:
    """Full EDA profile as a JSON-serialisable dictionary."""
    terms = list(config["data"]["terms"])
    outcomes = tables.get("term_outcomes", pd.DataFrame())
    students = tables.get("students", pd.DataFrame())
    programs = tables.get("programs", pd.DataFrame())

    profile: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "snapshot_date": str(config["data"]["snapshot_date"]),
        "terms": terms,
        "tables": {table: profile_table(table, frame) for table, frame in tables.items()},
        "totals": {
            "tables": len(tables),
            "rows": int(sum(len(frame) for frame in tables.values())),
            "columns": int(sum(frame.shape[1] for frame in tables.values())),
            "memory_mb": round(sum(float(f.memory_usage(deep=True).sum()) for f in tables.values()) / 1e6, 3),
        },
    }
    if not outcomes.empty:
        profile["target_balance"] = target_balance(outcomes, terms).to_dict(orient="records")
        profile["label_reasons"] = label_reasons(outcomes).to_dict(orient="records")
    if not students.empty and not outcomes.empty:
        for dimension in ("gender", "entry_mode", "scholarship", "accommodation", "is_international"):
            profile.setdefault("cohort_risk", {})[dimension] = cohort_risk_rates(
                outcomes, students, programs, dimension
            ).to_dict(orient="records")
        if not programs.empty:
            profile["cohort_risk"]["program"] = cohort_risk_rates(
                outcomes, students, programs, "program"
            ).to_dict(orient="records")

    numeric_columns = [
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
    correlation_frames = []
    for table, frame in tables.items():
        available = [column for column in numeric_columns if column in frame.columns]
        if len(available) >= 2:
            correlation_frames.append((table, frame, available))
    if correlation_frames:
        table, frame, available = max(correlation_frames, key=lambda item: len(item[2]))
        matrix = correlation_matrix(frame, available)
        profile["correlation"] = {
            "table": table,
            "matrix": matrix.to_dict(),
            "top_pairs": top_correlations(matrix),
        }

    profile["missingness"] = missingness(tables).to_dict(orient="records")
    profile["numeric_summary"] = numeric_summary(tables).to_dict(orient="records")
    return profile

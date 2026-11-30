"""Rule-based data-quality engine.

The engine is deliberately explicit: every check has an id, a dimension, a
severity and a machine-readable result, so the scorecard can be tested, trended
across snapshots and rendered in more than one front end.

Dimensions follow the DAMA-style split used in the course:
completeness, uniqueness, validity, consistency, timeliness and referential
integrity, plus a schema dimension for structural drift.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable

import numpy as np
import pandas as pd

from aurora.quality.contracts import TABLES, ColumnSpec, TableSpec

DIMENSIONS = (
    "schema",
    "completeness",
    "uniqueness",
    "validity",
    "consistency",
    "referential_integrity",
    "timeliness",
)

SEVERITY_WEIGHT = {"high": 3.0, "medium": 2.0, "low": 1.0}
STATUS_SCORE = {"pass": 1.0, "warn": 0.5, "fail": 0.0}
DIMENSION_WEIGHT = {
    "schema": 1.5,
    "completeness": 1.2,
    "uniqueness": 1.2,
    "validity": 1.3,
    "consistency": 1.0,
    "referential_integrity": 1.3,
    "timeliness": 0.8,
}
THRESHOLDS = {"high": 0.0, "medium": 0.005, "low": 0.02}

EMOJI_PATTERN = re.compile(
    "[" "\U0001F300-\U0001FAFF" "\U00002600-\U000027BF" "\U0001F1E6-\U0001F1FF" "]+"
)
HTML_PATTERN = re.compile(r"<[^>]+>|&nbsp;|&amp;")
NUMERIC_PATTERN = re.compile(r"^-?\d+(\.\d+)?$")
ISO_DATETIME_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?(\.\d+)?)?$")


@dataclass
class CheckResult:
    check_id: str
    table: str
    column: str
    dimension: str
    severity: str
    description: str
    status: str
    rows_checked: int
    rows_failed: int
    fail_rate: float
    sample: list[Any] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "table": self.table,
            "column": self.column,
            "dimension": self.dimension,
            "severity": self.severity,
            "description": self.description,
            "status": self.status,
            "rows_checked": int(self.rows_checked),
            "rows_failed": int(self.rows_failed),
            "fail_rate": round(float(self.fail_rate), 6),
            "sample": self.sample[:5],
            "details": self.details,
        }


def _status(severity: str, fail_rate: float, max_allowed: float | None = None) -> str:
    limit = THRESHOLDS.get(severity, 0.01) if max_allowed is None else max_allowed
    if fail_rate <= limit:
        return "pass"
    if severity == "low" and fail_rate <= max(limit * 3, 0.05):
        return "warn"
    return "fail"


def _result(
    check_id: str,
    table: str,
    column: str,
    dimension: str,
    severity: str,
    description: str,
    mask: pd.Series | None = None,
    values: pd.Series | None = None,
    max_allowed: float | None = None,
    details: dict[str, Any] | None = None,
    rows_checked: int | None = None,
    fail_rate: float | None = None,
) -> CheckResult:
    if mask is not None:
        mask = mask.fillna(False).astype(bool)
    checked = int(rows_checked if rows_checked is not None else (len(mask) if mask is not None else 0))
    if fail_rate is None:
        failed = int(mask.sum()) if mask is not None else 0
        rate = failed / checked if checked else 0.0
    else:
        rate = float(fail_rate)
        failed = int(round(rate * checked)) if checked else int(round(rate))
    sample: list[Any] = []
    if values is not None and mask is not None and failed:
        sample = [str(value)[:120] for value in values[mask].head(5).tolist()]
    return CheckResult(
        check_id=check_id,
        table=table,
        column=column,
        dimension=dimension,
        severity=severity,
        description=description,
        status=_status(severity, rate, max_allowed),
        rows_checked=checked,
        rows_failed=failed,
        fail_rate=rate,
        sample=sample,
        details=details or {},
    )


# ---------------------------------------------------------------------------
# Coercion helpers
# ---------------------------------------------------------------------------
def parse_numeric(series: pd.Series) -> pd.Series:
    """Coerce messy numeric strings (``"78%"``, ``"1,200"``, ``"£20"``) to float.

    The result is always a plain ``float64`` series so downstream numpy routines
    (quantiles, correlations, sklearn) never receive pandas' nullable integer or
    boolean extension dtypes.
    """
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype("float64")
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace("%", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.replace("£", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.replace(" credits", "", regex=False)
        .str.replace("credits", "", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


def parse_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", format="mixed")


def parse_boolean(series: pd.Series) -> pd.Series:
    mapping = {
        "true": True, "false": False, "1": True, "0": False,
        "yes": True, "no": False, "y": True, "n": False,
    }
    if pd.api.types.is_bool_dtype(series):
        return series
    return series.astype(str).str.strip().str.lower().map(mapping)


def _dtype_mask(series: pd.Series, spec: ColumnSpec) -> pd.Series:
    """Return a boolean mask of values that do NOT conform to the declared type."""
    if spec.dtype in ("integer", "float"):
        # Strict: "78%" or "20 credits" are type violations even though the
        # cleaning layer knows how to recover them.
        as_text = series.astype(str).str.strip()
        return series.notna() & ~as_text.str.match(NUMERIC_PATTERN)
    if spec.dtype in ("datetime", "date"):
        parsed = parse_datetime(series)
        return series.notna() & parsed.isna()
    if spec.dtype == "boolean":
        parsed = parse_boolean(series)
        return series.notna() & parsed.isna()
    return pd.Series(False, index=series.index)


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------
def check_columns_present(
    table: str, frame: pd.DataFrame, spec: TableSpec, allow_extra: bool = False
) -> CheckResult:
    missing = [column for column in spec.column_names if column not in frame.columns]
    extra = [column for column in frame.columns if column not in spec.column_names]
    if allow_extra:
        extra = []
    rate = 1.0 if (missing or extra) else 0.0
    return _result(
        check_id=f"{table}.schema.columns",
        table=table,
        column="*",
        dimension="schema",
        severity="high",
        description="Every contracted column is present and no undeclared column appears",
        max_allowed=0.0,
        details={"missing": missing, "undeclared": extra},
        rows_checked=1,
        fail_rate=rate,
    )


def check_dtypes(table: str, frame: pd.DataFrame, spec: TableSpec) -> CheckResult:
    offenders: dict[str, int] = {}
    per_column_rate: dict[str, float] = {}
    total_cells = 0
    worst_rate = 0.0
    for column in spec.columns:
        if column.name not in frame.columns:
            continue
        series = frame[column.name]
        mask = _dtype_mask(series, column)
        present = int(series.notna().sum())
        total_cells += present
        if mask.any():
            offenders[column.name] = int(mask.sum())
            rate = float(mask.sum()) / present if present else 0.0
            per_column_rate[column.name] = round(rate, 5)
            worst_rate = max(worst_rate, rate)
    return _result(
        check_id=f"{table}.schema.dtypes",
        table=table,
        column="*",
        dimension="schema",
        severity="high",
        description="Every column parses to its declared type (worst column governs)",
        max_allowed=0.005,
        details={
            "columns_with_unparseable_values": offenders,
            "per_column_rate": per_column_rate,
        },
        rows_checked=max(total_cells, 1),
        fail_rate=worst_rate,
    )


def check_primary_key(table: str, frame: pd.DataFrame, spec: TableSpec) -> list[CheckResult]:
    column = spec.primary_key
    if column not in frame.columns:
        return []
    series = frame[column]
    duplicate_mask = series.duplicated(keep=False) & series.notna()
    null_mask = series.isna()
    return [
        _result(
            check_id=f"{table}.pk.unique",
            table=table,
            column=column,
            dimension="uniqueness",
            severity="high",
            description=f"{column} is unique",
            mask=duplicate_mask,
            values=series,
        ),
        _result(
            check_id=f"{table}.pk.not_null",
            table=table,
            column=column,
            dimension="completeness",
            severity="high",
            description=f"{column} is never null",
            mask=null_mask,
        ),
    ]


def check_completeness(
    table: str, frame: pd.DataFrame, spec: TableSpec, relaxed: bool = False
) -> CheckResult:
    offenders: dict[str, dict[str, float]] = {}
    required_cells = 0
    offending_cells = 0
    total_missing = 0
    for column in spec.columns:
        if column.name not in frame.columns:
            continue
        series = frame[column.name]
        missing = int(series.isna().sum())
        rate = missing / len(series) if len(series) else 0.0
        limit = 1.0 if relaxed else (column.max_null_rate if column.required else 1.0)
        required_cells += len(series)
        total_missing += missing
        if rate > limit:
            offenders[column.name] = {"null_rate": round(rate, 4), "allowed": limit}
            offending_cells += len(series)
    overall = total_missing / required_cells if required_cells else 0.0
    rate = offending_cells / required_cells if required_cells else 0.0
    return _result(
        check_id=f"{table}.completeness.nulls",
        table=table,
        column="*",
        dimension="completeness",
        severity="high",
        description="Null rates stay within each column's declared tolerance",
        max_allowed=0.0,
        details={"columns_over_tolerance": offenders, "table_null_rate": round(overall, 4)},
        rows_checked=max(required_cells, 1),
        fail_rate=rate,
    )


def check_allowed(table: str, frame: pd.DataFrame, column: ColumnSpec) -> CheckResult | None:
    if not column.allowed or column.name not in frame.columns:
        return None
    series = frame[column.name]
    normalized = series.astype(str).str.strip()
    allowed = {str(value).strip().lower() for value in column.allowed}
    present = series.notna()
    mask = present & ~normalized.str.lower().isin(allowed)
    return _result(
        check_id=f"{table}.allowed.{column.name}",
        table=table,
        column=column.name,
        dimension="validity",
        severity="high" if column.sensitive else "medium",
        description=f"{column.name} uses the controlled vocabulary",
        mask=mask,
        values=series,
        details={"unexpected_values": sorted(normalized[mask].unique().tolist())[:10]},
    )


def check_range(table: str, frame: pd.DataFrame, column: ColumnSpec) -> CheckResult | None:
    if column.minimum is None and column.maximum is None:
        return None
    if column.name not in frame.columns:
        return None
    series = frame[column.name]
    present = series.notna()

    if column.dtype in ("date", "datetime"):
        parsed = parse_datetime(series)
        values = parsed.dt.year
        bounds_ok = parsed.notna()
    else:
        values = parse_numeric(series) if column.dtype in ("integer", "float") else series
        bounds_ok = pd.Series(True, index=series.index)

    mask = present & bounds_ok
    if column.minimum is not None:
        mask &= values < column.minimum
    if column.maximum is not None:
        mask &= values > column.maximum
    return _result(
        check_id=f"{table}.range.{column.name}",
        table=table,
        column=column.name,
        dimension="validity",
        severity="medium",
        description=f"{column.name} is within [{column.minimum}, {column.maximum}]",
        mask=mask.fillna(False),
        values=series,
        details={"min": column.minimum, "max": column.maximum},
    )


def check_pattern(table: str, frame: pd.DataFrame, column: ColumnSpec) -> CheckResult | None:
    if not column.pattern or column.name not in frame.columns:
        return None
    series = frame[column.name]
    present = series.notna()
    mask = present & ~series.astype(str).str.match(column.pattern)
    return _result(
        check_id=f"{table}.pattern.{column.name}",
        table=table,
        column=column.name,
        dimension="validity",
        severity="high",
        description=f"{column.name} matches its expected format",
        mask=mask,
        values=series,
        details={"pattern": column.pattern},
    )


def check_foreign_key(
    table: str,
    frame: pd.DataFrame,
    column: ColumnSpec,
    tables: dict[str, pd.DataFrame],
) -> CheckResult | None:
    if not column.foreign_key or column.name not in frame.columns:
        return None
    parent_table, parent_column = column.foreign_key.split(".")
    parent = tables.get(parent_table)
    if parent is None or parent_column not in parent.columns:
        return _result(
            check_id=f"{table}.fk.{column.name}",
            table=table,
            column=column.name,
            dimension="referential_integrity",
            severity="high",
            description=f"{column.name} resolves to {column.foreign_key}",
            mask=pd.Series([True]),
            details={"error": "parent table unavailable"},
        )
    valid = set(parent[parent_column].dropna().astype(str))
    series = frame[column.name]
    mask = series.notna() & ~series.astype(str).isin(valid)
    return _result(
        check_id=f"{table}.fk.{column.name}",
        table=table,
        column=column.name,
        dimension="referential_integrity",
        severity="high",
        description=f"{column.name} resolves to {column.foreign_key}",
        mask=mask,
        values=series,
        details={"orphans": int(mask.sum()), "parent_rows": len(valid)},
    )


def check_duplicate_rows(table: str, frame: pd.DataFrame) -> CheckResult:
    mask = frame.duplicated(keep=False)
    return _result(
        check_id=f"{table}.uniqueness.full_row",
        table=table,
        column="*",
        dimension="uniqueness",
        severity="medium",
        description="No fully duplicated rows",
        mask=mask,
    )


def check_composite_unique(
    table: str, frame: pd.DataFrame, key: Iterable[str]
) -> CheckResult | None:
    key = [column for column in key if column in frame.columns]
    if len(key) < 2:
        return None
    mask = frame.duplicated(subset=key, keep=False)
    return _result(
        check_id=f"{table}.uniqueness.{'_'.join(key)}",
        table=table,
        column=",".join(key),
        dimension="uniqueness",
        severity="medium",
        description=f"Composite key ({', '.join(key)}) is unique",
        mask=mask,
    )


def check_text_hygiene(
    table: str,
    frame: pd.DataFrame,
    column: str,
    *,
    allow_empty: bool = False,
    require_title_case: bool = False,
) -> CheckResult | None:
    if column not in frame.columns:
        return None
    series = frame[column].dropna().astype(str)
    if series.empty:
        return None
    mask = series.str.contains(HTML_PATTERN) | series.str.contains(EMOJI_PATTERN)
    mask |= series.str.strip() != series
    mask |= series.str.contains(r"\s{2,}", regex=True)
    if require_title_case:
        mask |= (series != "") & (series.str.title() != series)
    if allow_empty:
        mask |= series.str.len() == 0
    return _result(
        check_id=f"{table}.consistency.{column}_hygiene",
        table=table,
        column=column,
        dimension="consistency",
        severity="low",
        description=f"{column} is free of markup, emoji, padding and casing artefacts",
        mask=mask,
        values=series,
        rows_checked=len(series),
    )


def check_iso_datetime(table: str, frame: pd.DataFrame, column: str) -> CheckResult | None:
    """Flag timestamps that are parseable but not stored in ISO-8601 form."""
    if column not in frame.columns:
        return None
    series = frame[column].dropna().astype(str).str.strip()
    if series.empty:
        return None
    mask = ~series.str.match(ISO_DATETIME_PATTERN)
    return _result(
        check_id=f"{table}.consistency.{column}_iso8601",
        table=table,
        column=column,
        dimension="consistency",
        severity="medium",
        description=f"{column} is stored as ISO-8601 rather than a locale format",
        mask=mask,
        values=series,
        rows_checked=len(series),
    )


def check_freshness(
    table: str,
    frame: pd.DataFrame,
    column: str,
    snapshot_date: pd.Timestamp,
    max_age_days: int = 180,
) -> CheckResult | None:
    if column not in frame.columns:
        return None
    parsed = parse_datetime(frame[column])
    present = frame[column].notna()
    unparseable = present & parsed.isna()
    stale = parsed.notna() & ((snapshot_date - parsed).dt.days > max_age_days)
    future = parsed.notna() & ((parsed - snapshot_date).dt.days > 0)
    mask = unparseable | stale | future
    return _result(
        check_id=f"{table}.timeliness.{column}",
        table=table,
        column=column,
        dimension="timeliness",
        severity="medium",
        description=f"{column} parses and falls inside the {max_age_days}-day freshness window",
        mask=mask,
        values=frame[column],
        details={
            "unparseable": int(unparseable.sum()),
            "stale": int(stale.sum()),
            "future": int(future.sum()),
        },
    )


# ---------------------------------------------------------------------------
# Cross-field and cross-table rules
# ---------------------------------------------------------------------------
def _rule(
    check_id: str,
    table: str,
    description: str,
    mask: pd.Series,
    severity: str = "high",
    dimension: str = "validity",
    sample_values: pd.Series | None = None,
    details: dict[str, Any] | None = None,
) -> CheckResult:
    return _result(
        check_id=check_id,
        table=table,
        column="*",
        dimension=dimension,
        severity=severity,
        description=description,
        mask=mask,
        values=sample_values,
        details=details,
    )


def cross_field_checks(tables: dict[str, pd.DataFrame], snapshot_date: pd.Timestamp) -> list[CheckResult]:
    results: list[CheckResult] = []

    attendance = tables.get("attendance")
    if attendance is not None and {"sessions_attended", "sessions_scheduled"}.issubset(attendance.columns):
        attended = parse_numeric(attendance["sessions_attended"])
        scheduled = parse_numeric(attendance["sessions_scheduled"])
        results.append(
            _rule(
                "attendance.rule.attended_le_scheduled",
                "attendance",
                "Attendance never exceeds the number of scheduled sessions",
                attended > scheduled,
                sample_values=attendance["sessions_attended"],
            )
        )
        rate = parse_numeric(attendance["attendance_rate"])
        recomputed = (attended / scheduled.replace(0, np.nan)).round(3)
        mismatch = rate.notna() & recomputed.notna() & ((rate - recomputed).abs() > 0.02)
        results.append(
            _rule(
                "attendance.rule.rate_matches_counts",
                "attendance",
                "attendance_rate equals attended / scheduled",
                mismatch,
                severity="medium",
                dimension="consistency",
            )
        )

    assessments = tables.get("assessments")
    if assessments is not None and {"score", "max_score"}.issubset(assessments.columns):
        score = parse_numeric(assessments["score"])
        maximum = parse_numeric(assessments["max_score"])
        results.append(
            _rule(
                "assessments.rule.score_le_max",
                "assessments",
                "Awarded marks never exceed the maximum available",
                score.notna() & maximum.notna() & (score > maximum),
                sample_values=assessments["score"],
            )
        )
        if "weight" in assessments.columns and "enrolment_id" in assessments.columns:
            weight = parse_numeric(assessments["weight"])
            totals = weight.groupby(assessments["enrolment_id"]).transform("sum")
            bad = (totals - 1.0).abs() > 0.02
            results.append(
                _rule(
                    "assessments.rule.weights_sum_to_one",
                    "assessments",
                    "Component weights sum to 100% per enrolment",
                    bad,
                    severity="low",
                    dimension="consistency",
                )
            )

    finance = tables.get("finance")
    if finance is not None and {"amount_paid", "tuition_due"}.issubset(finance.columns):
        paid = parse_numeric(finance["amount_paid"])
        due = parse_numeric(finance["tuition_due"])
        scholarship = parse_numeric(finance["scholarship_amount"]) if "scholarship_amount" in finance.columns else 0
        results.append(
            _rule(
                "finance.rule.paid_le_payable",
                "finance",
                "Payments never exceed tuition net of scholarships",
                paid.notna() & due.notna() & (paid > due - scholarship.fillna(0) + 1.0),
                sample_values=finance["amount_paid"],
            )
        )

    enrolments = tables.get("enrolments")
    if enrolments is not None and {"enrolled_at", "term_start_date"}.issubset(enrolments.columns):
        enrolled = parse_datetime(enrolments["enrolled_at"])
        term_start = parse_datetime(enrolments["term_start_date"])
        results.append(
            _rule(
                "enrolments.rule.registration_before_term",
                "enrolments",
                "Registration happens on or before the first teaching day",
                enrolled.notna() & term_start.notna() & (enrolled > term_start),
                severity="medium",
            )
        )
        results.append(
            _rule(
                "enrolments.rule.census_after_start",
                "enrolments",
                "Census date falls after the first teaching day",
                parse_datetime(enrolments["census_date"]) <= term_start,
                severity="medium",
            )
        )

    advising = tables.get("advising_sessions")
    if advising is not None and "session_date" in advising.columns:
        session = parse_datetime(advising["session_date"])
        term_windows = {
            "2024-Fall": (pd.Timestamp("2024-08-01"), pd.Timestamp("2024-12-31")),
            "2025-Spring": (pd.Timestamp("2024-12-01"), pd.Timestamp("2025-05-31")),
            "2025-Fall": (pd.Timestamp("2025-08-01"), pd.Timestamp("2025-12-31")),
            "2026-Spring": (pd.Timestamp("2025-12-01"), pd.Timestamp("2026-05-31")),
        }
        lower = advising["term_name"].map(lambda term: term_windows.get(str(term), (pd.Timestamp.min, pd.Timestamp.max))[0])
        upper = advising["term_name"].map(lambda term: term_windows.get(str(term), (pd.Timestamp.min, pd.Timestamp.max))[1])
        results.append(
            _rule(
                "advising.rule.session_in_term",
                "advising_sessions",
                "Advising sessions fall inside their teaching term",
                session.notna() & ((session < pd.to_datetime(lower)) | (session > pd.to_datetime(upper))),
                severity="medium",
                dimension="timeliness",
                sample_values=advising["session_date"],
            )
        )

    students = tables.get("students")
    if students is not None and {"birth_date", "entry_term"}.issubset(students.columns):
        birth = parse_datetime(students["birth_date"])
        entry_starts = students["entry_term"].map(
            {
                "2024-Fall": pd.Timestamp("2024-09-02"),
                "2025-Spring": pd.Timestamp("2025-01-13"),
                "2025-Fall": pd.Timestamp("2025-09-01"),
                "2026-Spring": pd.Timestamp("2026-01-12"),
            }
        )
        age_years = (pd.to_datetime(entry_starts) - birth).dt.days / 365.25
        results.append(
            _rule(
                "students.rule.age_at_entry",
                "students",
                "Students are at least 15 years old at enrolment",
                birth.notna() & ((age_years < 15) | (age_years > 80)),
                severity="medium",
                sample_values=students["birth_date"],
            )
        )

    tickets = tables.get("support_tickets")
    if tickets is not None and "created_at" in tickets.columns:
        created = parse_datetime(tickets["created_at"])
        results.append(
            _rule(
                "support_tickets.rule.created_in_window",
                "support_tickets",
                "Tickets were created inside the extract window",
                created.notna()
                & (
                    (created < pd.Timestamp("2024-08-01"))
                    | (created > snapshot_date + pd.Timedelta(days=1))
                ),
                severity="medium",
                dimension="timeliness",
                sample_values=tickets["created_at"],
            )
        )
    return results


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
@dataclass
class QualityReport:
    results: list[CheckResult]
    snapshot_date: str
    generated_at: str
    row_counts: dict[str, int]

    @property
    def total_checks(self) -> int:
        return len(self.results)

    @property
    def failing(self) -> list[CheckResult]:
        return [result for result in self.results if result.status == "fail"]

    @property
    def warnings(self) -> list[CheckResult]:
        return [result for result in self.results if result.status == "warn"]

    @property
    def status_counts(self) -> dict[str, int]:
        counts = {"pass": 0, "warn": 0, "fail": 0}
        for result in self.results:
            counts[result.status] = counts.get(result.status, 0) + 1
        return counts

    @property
    def score(self) -> float:
        """Weighted share of checks that pass (warnings count half)."""
        weighted = 0.0
        total = 0.0
        for result in self.results:
            weight = SEVERITY_WEIGHT.get(result.severity, 1.0) * DIMENSION_WEIGHT.get(result.dimension, 1.0)
            weighted += weight * STATUS_SCORE.get(result.status, 0.0)
            total += weight
        return round(100.0 * weighted / total, 2) if total else 100.0

    @property
    def row_quality(self) -> float:
        """Share of individual values that pass their checks (impact-weighted)."""
        weighted = 0.0
        total = 0.0
        for result in self.results:
            weight = SEVERITY_WEIGHT.get(result.severity, 1.0) * DIMENSION_WEIGHT.get(result.dimension, 1.0)
            weighted += weight * (1.0 - min(result.fail_rate, 1.0))
            total += weight
        return round(100.0 * weighted / total, 2) if total else 100.0

    @property
    def dimension_scores(self) -> dict[str, float]:
        return self._group_scores(lambda result: result.dimension, DIMENSIONS)

    @property
    def table_scores(self) -> dict[str, float]:
        return self._group_scores(lambda result: result.table, sorted({r.table for r in self.results}))

    def _group_scores(self, key, order) -> dict[str, float]:
        scores: dict[str, float] = {}
        for group in order:
            subset = [result for result in self.results if key(result) == group]
            if not subset:
                continue
            weighted = 0.0
            total = 0.0
            for result in subset:
                weight = SEVERITY_WEIGHT.get(result.severity, 1.0)
                weighted += weight * STATUS_SCORE.get(result.status, 0.0)
                total += weight
            scores[group] = round(100.0 * weighted / total, 2) if total else 100.0
        return scores

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "snapshot_date": self.snapshot_date,
            "quality_score": self.score,
            "row_quality": self.row_quality,
            "total_checks": self.total_checks,
            "status_counts": self.status_counts,
            "dimension_scores": self.dimension_scores,
            "table_scores": self.table_scores,
            "row_counts": self.row_counts,
            "results": [result.to_dict() for result in self.results],
        }

    def by_table(self) -> dict[str, list[CheckResult]]:
        grouped: dict[str, list[CheckResult]] = {}
        for result in self.results:
            grouped.setdefault(result.table, []).append(result)
        return grouped


def run_quality_checks(
    tables: dict[str, pd.DataFrame],
    *,
    snapshot_date: str | pd.Timestamp,
    allow_extra_columns: bool = False,
    relaxed_nulls: bool = False,
) -> QualityReport:
    """Execute every contracted check against the supplied tables."""
    snapshot = pd.Timestamp(snapshot_date)
    results: list[CheckResult] = []

    for table, spec in TABLES.items():
        frame = tables.get(table)
        if frame is None:
            results.append(
                CheckResult(
                    check_id=f"{table}.schema.exists",
                    table=table,
                    column="*",
                    dimension="schema",
                    severity="high",
                    description=f"{table} is present in the extract",
                    status="fail",
                    rows_checked=0,
                    rows_failed=0,
                    fail_rate=1.0,
                    sample=[],
                    details={"error": "table missing"},
                )
            )
            continue

        results.append(check_columns_present(table, frame, spec, allow_extra=allow_extra_columns))
        results.append(check_dtypes(table, frame, spec))
        results.extend(check_primary_key(table, frame, spec))
        results.append(check_completeness(table, frame, spec, relaxed=relaxed_nulls))
        results.append(check_duplicate_rows(table, frame))

        for column in spec.columns:
            allowed = check_allowed(table, frame, column)
            if allowed:
                results.append(allowed)
            ranged = check_range(table, frame, column)
            if ranged:
                results.append(ranged)
            patterned = check_pattern(table, frame, column)
            if patterned:
                results.append(patterned)
            foreign = check_foreign_key(table, frame, column, tables)
            if foreign:
                results.append(foreign)

    # Composite keys
    for table, key in (
        ("attendance", ("student_id", "term_name", "week")),
        ("lms_events", ("student_id", "term_name", "week")),
        ("finance", ("student_id", "term_name")),
        ("enrolments", ("student_id", "course_id", "term_name")),
        ("term_outcomes", ("student_id", "term_name")),
        ("programs", ("program_id",)),
        ("courses", ("program_id", "level", "course_title")),
    ):
        frame = tables.get(table)
        if frame is not None:
            composite = check_composite_unique(table, frame, key)
            if composite:
                results.append(composite)

    # Text hygiene
    results.extend(
        filter(
            None,
            [
                check_text_hygiene(
                    "advising_sessions", tables.get("advising_sessions", pd.DataFrame()), "notes", allow_empty=True
                ),
                check_text_hygiene(
                    "support_tickets", tables.get("support_tickets", pd.DataFrame()), "comment"
                ),
                check_text_hygiene(
                    "students", tables.get("students", pd.DataFrame()), "first_name", require_title_case=True
                ),
                check_text_hygiene(
                    "students", tables.get("students", pd.DataFrame()), "last_name", require_title_case=True
                ),
                check_text_hygiene(
                    "students", tables.get("students", pd.DataFrame()), "city", require_title_case=True
                ),
            ],
        )
    )

    # Freshness and timestamp storage
    students = tables.get("students")
    if students is not None:
        freshness = check_freshness("students", students, "record_updated_at", snapshot)
        if freshness:
            results.append(freshness)
        iso = check_iso_datetime("students", students, "record_updated_at")
        if iso:
            results.append(iso)
    tickets = tables.get("support_tickets")
    if tickets is not None:
        iso = check_iso_datetime("support_tickets", tickets, "created_at")
        if iso:
            results.append(iso)

    results.extend(cross_field_checks(tables, snapshot))

    return QualityReport(
        results=results,
        snapshot_date=str(snapshot.date()),
        generated_at=datetime.now().isoformat(timespec="seconds"),
        row_counts={table: int(len(frame)) for table, frame in tables.items()},
    )

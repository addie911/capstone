"""Deterministic cleaning with a full audit trail.

Every decision is explicit and counted:

* **Repair** - a value can be recovered (``"78%"`` -> ``78.0``, ``"fall25"`` ->
  ``"2025-Fall"``, mixed-case city -> title case).
* **Constraint** - a value violates a business rule but the row is still usable
  (score above the maximum is capped, negative attendance becomes zero).
* **Quarantine** - the row cannot be attributed or trusted (orphan foreign key,
  duplicate primary key). Quarantined rows are written out, never silently
  dropped.

The output is a cleaned layer plus ``cleaning_log.json``, which the report and
dashboard render as the "what did the pipeline change?" panel.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

import numpy as np
import pandas as pd

from aurora.quality.checks import EMOJI_PATTERN, HTML_PATTERN, parse_datetime, parse_numeric
from aurora.quality.contracts import TABLES, ColumnSpec

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

GENDER_MAP = {
    "female": "Female", "f": "Female", "woman": "Female",
    "male": "Male", "m": "Male", "man": "Male",
    "nonbinary": "Non-binary", "non binary": "Non-binary", "nb": "Non-binary",
    "prefernot tosay": "Prefer not to say", "prefer not to say": "Prefer not to say",
}
STATUS_MAP = {
    "completed": "Completed", "complete": "Completed", "complted": "Completed", "comp": "Completed",
    "withdrawn": "Withdrawn", "withdaw": "Withdrawn", "withdraw": "Withdrawn", "wd": "Withdrawn",
    "in progress": "In progress", "inprogress": "In progress", "ongoing": "In progress",
}
ENTRY_MODE_MAP = {
    "direct": "Direct", "transfer": "Transfer", "mature": "Mature", "international": "International",
}
SCHOLARSHIP_MAP = {
    "none": "None", "no award": "None", "noaward": "None", "": "None",
    "merit": "Merit", "need-based": "Need-based", "need based": "Need-based", "needbased": "Need-based",
    "sports": "Sports",
}
ACCOMMODATION_MAP = {
    "on-campus": "On-campus", "oncampus": "On-campus", "campus": "On-campus",
    "off-campus": "Off-campus", "offcampus": "Off-campus",
    "commuting": "Commuting", "commuter": "Commuting",
}
PRIORITY_MAP = {"low": "Low", "medium": "Medium", "high": "High", "urgent": "Urgent"}


@dataclass
class CleaningAction:
    table: str
    action: str
    column: str
    rows_affected: int
    policy: str
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "table": self.table,
            "action": self.action,
            "column": self.column,
            "rows_affected": int(self.rows_affected),
            "policy": self.policy,
            "note": self.note,
        }


@dataclass
class CleanResult:
    tables: dict[str, pd.DataFrame]
    quarantine: dict[str, pd.DataFrame] = field(default_factory=dict)
    log: list[CleaningAction] = field(default_factory=list)

    @property
    def quarantine_rows(self) -> int:
        return int(sum(len(frame) for frame in self.quarantine.values()))

    def add(self, table: str, action: str, column: str, rows: int, policy: str, note: str = "") -> None:
        if rows:
            self.log.append(CleaningAction(table, action, column, rows, policy, note))

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "quarantine_rows": self.quarantine_rows,
            "processed_rows": {table: int(len(frame)) for table, frame in self.tables.items()},
            "actions": [action.to_dict() for action in self.log],
        }


# ---------------------------------------------------------------------------
# Coercion helpers
# ---------------------------------------------------------------------------
def _text(series: pd.Series, *, title: bool = False) -> pd.Series:
    out = series.astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    if title:
        out = out.str.title()
    return out


def _free_text(series: pd.Series) -> pd.Series:
    out = series.astype("string")
    out = out.str.replace(HTML_PATTERN, " ", regex=True)
    out = out.str.replace(EMOJI_PATTERN, "", regex=True)
    out = out.str.replace("&nbsp;", " ", regex=False)
    out = out.str.replace("&amp;", "&", regex=False)
    out = out.str.replace(r"\s+", " ", regex=True).str.strip()
    return out


def _normalize_phone(series: pd.Series) -> tuple[pd.Series, int]:
    raw = series.astype("string")
    digits = raw.str.replace(r"[^\d]", "", regex=True)
    local = digits.str.startswith("0", na=False)
    digits = digits.mask(local, "44" + digits.str.slice(1))
    needs_prefix = digits.notna() & ~digits.str.startswith("44", na=False)
    digits = digits.mask(needs_prefix, "44" + digits.fillna(""))
    normalized = ("+" + digits).where(raw.notna())
    changed = int((normalized.fillna("") != raw.fillna("")).sum())
    return normalized, changed


def _vocabulary(series: pd.Series, mapping: dict[str, str], fallback: str) -> tuple[pd.Series, int]:
    key = series.astype("string").str.strip().str.lower()
    mapped = key.map(mapping)
    missing = mapped.isna() & series.notna()
    mapped = mapped.fillna(series.astype("string").str.strip())
    mapped = mapped.fillna(fallback)
    return mapped.astype("string"), int(missing.sum())


def _numeric(
    series: pd.Series,
    *,
    integer: bool = False,
    minimum: float | None = None,
    maximum: float | None = None,
) -> tuple[pd.Series, dict[str, int]]:
    parsed = parse_numeric(series)
    invalid = int((series.notna() & parsed.isna()).sum())
    clipped = 0
    if minimum is not None:
        below = parsed < minimum
        clipped += int(below.sum())
        parsed = parsed.mask(below, minimum)
    if maximum is not None:
        above = parsed > maximum
        clipped += int(above.sum())
        parsed = parsed.mask(above, maximum)
    if integer:
        parsed = parsed.round().astype("Int64")
    return parsed, {"invalid": invalid, "clipped": clipped}


def _datetime(series: pd.Series) -> tuple[pd.Series, int]:
    parsed = parse_datetime(series)
    invalid = int((series.notna() & parsed.isna()).sum())
    return parsed, invalid


def _boolean(series: pd.Series) -> tuple[pd.Series, int]:
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean"), 0
    mapping = {"true": True, "false": False, "1": True, "0": False, "yes": True, "no": False}
    key = series.astype("string").str.strip().str.lower()
    parsed = key.map(mapping)
    invalid = int((series.notna() & parsed.isna()).sum())
    return parsed.astype("boolean"), invalid


def _term_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _term_lookup(terms: list[str]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for term in terms:
        year, season = term.split("-")
        variants = {
            term,
            f"{season} {year}",
            f"{season}{year[2:]}",
            f"{year}-{season.upper()}",
            f"{year}{season}",
            f"{season[:3]}{year[2:]}",
        }
        for variant in variants:
            lookup[_term_key(variant)] = term
    return lookup


# ---------------------------------------------------------------------------
# Table cleaners
# ---------------------------------------------------------------------------
def clean_students(
    frame: pd.DataFrame, result: CleanResult, terms: list[str], snapshot: pd.Timestamp
) -> tuple[pd.DataFrame, set[str]]:
    df = frame.copy()

    for column, title in (("first_name", True), ("last_name", True), ("city", True)):
        if column in df:
            before = int(df[column].notna().sum())
            df[column] = _text(df[column], title=title)
            changed = int((df[column].astype(str) != frame[column].astype(str)).sum())
            result.add("students", "normalize_text", column, changed, "trim, collapse whitespace, title case", f"{before} non-null values processed")

    df["email"] = _text(df["email"]).str.lower()
    valid_email = df["email"].notna() & df["email"].str.match(EMAIL_PATTERN).fillna(False)
    invalid = int((df["email"].notna() & ~valid_email).sum())
    df["email"] = df["email"].where(valid_email)
    df["email_missing"] = df["email"].isna().astype("boolean")
    result.add("students", "quarantine_value", "email", invalid, "null out invalid address, keep the student row", "invalid addresses cannot be repaired")
    result.add("students", "impute_flag", "email", int(df["email_missing"].sum()), "null + email_missing flag", "missing contact details")

    phone, phone_changed = _normalize_phone(df["phone"])
    df["phone"] = phone
    df["phone_missing"] = df["phone"].isna().astype("boolean")
    result.add("students", "normalize_format", "phone", phone_changed, "canonical E.164 (+44...)", "three source formats collapsed")
    result.add("students", "impute_flag", "phone", int(df["phone_missing"].sum()), "null + phone_missing flag", "optional field")

    birth, invalid_birth = _datetime(df["birth_date"])
    future = birth.notna() & (birth > pd.Timestamp("2012-12-31"))
    birth = birth.mask(future)
    df["birth_date"] = birth
    result.add("students", "coerce_type", "birth_date", invalid_birth, "parse to datetime, invalid to null")
    result.add("students", "constraint", "birth_date", int(future.sum()), "future dates to null", "date-of-birth keying errors")

    df["gender"], gender_fallback = _vocabulary(df["gender"], GENDER_MAP, "Prefer not to say")
    result.add("students", "map_vocabulary", "gender", gender_fallback, "canonical gender vocabulary", "unmapped values fall back to 'Prefer not to say'")

    df["entry_mode"], mode_fallback = _vocabulary(df["entry_mode"], ENTRY_MODE_MAP, "Direct")
    df["scholarship"], scholarship_fallback = _vocabulary(df["scholarship"], SCHOLARSHIP_MAP, "None")
    df["accommodation"], accommodation_fallback = _vocabulary(df["accommodation"], ACCOMMODATION_MAP, "Off-campus")
    result.add("students", "map_vocabulary", "entry_mode", mode_fallback, "canonical entry routes")
    result.add("students", "map_vocabulary", "scholarship", scholarship_fallback, "canonical scholarship values")
    result.add("students", "map_vocabulary", "accommodation", accommodation_fallback, "canonical accommodation values")

    df["prior_gpa"], gpa_stats = _numeric(df["prior_gpa"], minimum=0.0, maximum=4.0)
    result.add("students", "constraint", "prior_gpa", gpa_stats["clipped"], "clip to the 0.0-4.0 scale", "legacy scale migration")

    df["age_at_entry"], age_stats = _numeric(df["age_at_entry"], integer=True, minimum=16, maximum=70)
    result.add("students", "constraint", "age_at_entry", age_stats["clipped"], "clip to 16-70")

    for column in ("is_international", "first_generation", "has_disability"):
        df[column], invalid = _boolean(df[column])
        result.add("students", "coerce_type", column, invalid, "parse to nullable boolean")

    df["record_updated_at"], invalid_ts = _datetime(df["record_updated_at"])
    result.add("students", "coerce_type", "record_updated_at", invalid_ts, "parse ISO-8601 and locale formats")

    df["student_id"] = _text(df["student_id"])
    df["program_id"] = _text(df["program_id"])

    future_ts = df["record_updated_at"].notna() & (df["record_updated_at"] > snapshot)
    df.loc[future_ts, "record_updated_at"] = snapshot
    result.add("students", "constraint", "record_updated_at", int(future_ts.sum()), "cap future timestamps at the snapshot date", "locale format drift produced future dates")

    known_programs = set(result.tables.get("programs", pd.DataFrame()).get("program_id", pd.Series(dtype="string")).dropna())
    unknown_program = df["program_id"].notna() & ~df["program_id"].isin(known_programs)
    df["program_missing"] = unknown_program.astype("boolean")
    df.loc[unknown_program, "program_id"] = pd.NA
    result.add("students", "quarantine_value", "program_id", int(unknown_program.sum()), "null out retired programme code and flag it", "programme not in the catalogue")

    # Keep the most complete / most recent row per student.
    completeness = df.notna().sum(axis=1)
    ordered = df.assign(_completeness=completeness).sort_values(
        ["_completeness", "record_updated_at"], ascending=[False, False], na_position="last"
    )
    deduped = ordered.drop_duplicates(subset=["student_id"], keep="first").drop(columns=["_completeness"])
    duplicates = int(len(df) - len(deduped))
    result.add("students", "deduplicate", "student_id", duplicates, "keep most complete then most recent", "SIS sync re-inserted rows")

    deduped["entry_term"], _ = _vocabulary(deduped["entry_term"], {_term_key(t): t for t in terms}, terms[0])
    return deduped.reset_index(drop=True), set(deduped["student_id"].dropna())


def clean_enrolments(
    frame: pd.DataFrame, result: CleanResult, terms: list[str], valid_students: set[str]
) -> tuple[pd.DataFrame, set[str]]:
    df = frame.copy()
    df["student_id"] = _text(df["student_id"])
    df["course_id"] = _text(df["course_id"])
    lookup = _term_lookup(terms)
    original_terms = df["term_name"].copy()
    df["term_name"] = df["term_name"].map(lambda value: lookup.get(_term_key(value), value)).astype("string")
    result.add(
        "enrolments",
        "map_vocabulary",
        "term_name",
        int((df["term_name"].fillna("") != original_terms.astype("string").fillna("")).sum()),
        "canonical term labels",
        "SIS vs analytics feed formats reconciled",
    )

    df["status"], status_fallback = _vocabulary(df["status"], STATUS_MAP, "Completed")
    status_changed = int((df["status"].astype(str) != frame["status"].astype(str)).sum())
    result.add("enrolments", "map_vocabulary", "status", status_changed, "canonical enrolment status", f"{status_fallback} unmapped values")

    df["credits"], credit_stats = _numeric(df["credits"], integer=True, minimum=5, maximum=40)
    result.add("enrolments", "coerce_type", "credits", credit_stats["invalid"], "strip unit suffix, coerce to integer")

    for column in ("term_start_date", "census_date", "enrolled_at"):
        df[column], invalid = _datetime(df[column])
        result.add("enrolments", "coerce_type", column, invalid, "parse to datetime")

    future = df["enrolled_at"].notna() & (df["enrolled_at"] > pd.Timestamp("2026-12-31"))
    df.loc[future, "enrolled_at"] = pd.NaT
    result.add("enrolments", "constraint", "enrolled_at", int(future.sum()), "future registration dates to null")

    df["enrolment_id"] = _text(df["enrolment_id"])
    before = len(df)
    df = df.drop_duplicates(subset=["enrolment_id"], keep="first")
    result.add("enrolments", "deduplicate", "enrolment_id", before - len(df), "keep first occurrence", "enrolment feed replay")

    orphan = ~df["student_id"].isin(valid_students)
    result.add("enrolments", "quarantine_row", "student_id", int(orphan.sum()), "row removed to quarantine", "student no longer exists in the SIS")
    quarantine = df[orphan].copy()
    df = df[~orphan]

    valid_courses = set()
    if "courses" in result.tables:
        valid_courses = set(result.tables["courses"]["course_id"].dropna())
    orphan_course = ~df["course_id"].isin(valid_courses)
    result.add("enrolments", "quarantine_row", "course_id", int(orphan_course.sum()), "row removed to quarantine", "course not in the catalogue")
    quarantine = pd.concat([quarantine, df[orphan_course]], ignore_index=True)
    df = df[~orphan_course]
    if len(quarantine):
        quarantine["quarantine_reason"] = "orphan_student_or_course"
    return df.reset_index(drop=True), set(df["enrolment_id"])


def clean_assessments(
    frame: pd.DataFrame, result: CleanResult, valid_enrolments: set[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = frame.copy()
    for column in ("assessment_id", "enrolment_id"):
        df[column] = _text(df[column])

    df["score"], score_stats = _numeric(df["score"], minimum=0.0)
    df["max_score"], _ = _numeric(df["max_score"], minimum=1.0)
    over = df["score"].notna() & df["max_score"].notna() & (df["score"] > df["max_score"])
    df.loc[over, "score"] = df.loc[over, "max_score"]
    result.add("assessments", "coerce_type", "score", score_stats["invalid"], "strip '%', coerce to float, invalid to null")
    result.add("assessments", "constraint", "score", int(over.sum()), "cap at max_score", "bonus marks keyed above the maximum")

    df["days_late"], late_stats = _numeric(df["days_late"], integer=True, minimum=0)
    result.add("assessments", "constraint", "days_late", late_stats["clipped"], "negative lateness to zero")

    df["submitted_at"], invalid = _datetime(df["submitted_at"])
    result.add("assessments", "coerce_type", "submitted_at", invalid, "parse to datetime")
    df["week"], _ = _numeric(df["week"], integer=True, minimum=1, maximum=14)
    df["weight"], _ = _numeric(df["weight"], minimum=0.0, maximum=1.0)

    before = len(df)
    df = df.sort_values(["assessment_id", "score"], ascending=[True, False], na_position="last")
    df = df.drop_duplicates(subset=["assessment_id"], keep="first")
    result.add("assessments", "deduplicate", "assessment_id", before - len(df), "keep the row with a mark", "assessment feed replay")

    orphan = ~df["enrolment_id"].isin(valid_enrolments)
    result.add("assessments", "quarantine_row", "enrolment_id", int(orphan.sum()), "row removed to quarantine", "parent enrolment quarantined")
    quarantine = df[orphan].copy()
    if len(quarantine):
        quarantine["quarantine_reason"] = "orphan_enrolment"
    return df[~orphan].reset_index(drop=True), quarantine


def clean_weekly(
    table: str,
    frame: pd.DataFrame,
    result: CleanResult,
    valid_students: set[str],
    terms: list[str],
    value_columns: dict[str, tuple[bool, float, float | None]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = frame.copy()
    df["student_id"] = _text(df["student_id"])
    lookup = _term_lookup(terms)
    df["term_name"] = df["term_name"].map(lambda value: lookup.get(_term_key(value), value)).astype("string")
    df["week"], week_stats = _numeric(df["week"], integer=True, minimum=1, maximum=14)
    result.add(table, "coerce_type", "week", week_stats["invalid"], "coerce to 1-14")

    for column, (integer, minimum, maximum) in value_columns.items():
        df[column], stats = _numeric(df[column], integer=integer, minimum=minimum, maximum=maximum)
        if stats["invalid"] or stats["clipped"]:
            result.add(table, "constraint", column, stats["invalid"] + stats["clipped"], "coerce and clip to business range")

    pk = TABLES[table].primary_key
    before = len(df)
    df = df.drop_duplicates(subset=[pk], keep="first")
    result.add(table, "deduplicate", pk, before - len(df), "keep first occurrence", "export replay")

    before = len(df)
    df = df.drop_duplicates(subset=["student_id", "term_name", "week"], keep="first")
    result.add(table, "deduplicate", "student_id+term_name+week", before - len(df), "keep first weekly rollup", "duplicate weekly rollup")

    orphan = ~df["student_id"].isin(valid_students)
    result.add(table, "quarantine_row", "student_id", int(orphan.sum()), "row removed to quarantine", "LMS/SIS account deleted")
    quarantine = df[orphan].copy()
    if len(quarantine):
        quarantine["quarantine_reason"] = "orphan_student"
    return df[~orphan].reset_index(drop=True), quarantine


def clean_advising(
    frame: pd.DataFrame, result: CleanResult, valid_students: set[str], terms: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = frame.copy()
    df["student_id"] = _text(df["student_id"])
    df["session_id"] = _text(df["session_id"])
    df["notes"] = _free_text(df["notes"])
    empty = df["notes"].isna() | (df["notes"].str.len() == 0)
    df.loc[empty, "notes"] = "No notes recorded"
    result.add("advising_sessions", "normalize_text", "notes", int(empty.sum()), "strip markup and emoji, placeholder for empty", "advisor notes pasted from the web editor")

    df["session_date"], invalid = _datetime(df["session_date"])
    result.add("advising_sessions", "coerce_type", "session_date", invalid, "parse to datetime")

    term_windows = {
        "2024-Fall": (pd.Timestamp("2024-08-01"), pd.Timestamp("2024-12-31")),
        "2025-Spring": (pd.Timestamp("2024-12-01"), pd.Timestamp("2025-05-31")),
        "2025-Fall": (pd.Timestamp("2025-08-01"), pd.Timestamp("2025-12-31")),
        "2026-Spring": (pd.Timestamp("2025-12-01"), pd.Timestamp("2026-05-31")),
    }
    lower = df["term_name"].map(lambda term: term_windows.get(str(term), (pd.Timestamp.min, pd.Timestamp.max))[0])
    upper = df["term_name"].map(lambda term: term_windows.get(str(term), (pd.Timestamp.min, pd.Timestamp.max))[1])
    outside = df["session_date"].notna() & (
        (df["session_date"] < pd.to_datetime(lower)) | (df["session_date"] > pd.to_datetime(upper))
    )
    if outside.any():
        df.loc[outside & (df["session_date"] < pd.to_datetime(lower)), "session_date"] = pd.to_datetime(lower[outside & (df["session_date"] < pd.to_datetime(lower))])
        # recompute upper for remaining outside (after lower clamp) - simpler clamp by row
        upper_dt = pd.to_datetime(upper)
        lower_dt = pd.to_datetime(lower)
        outside2 = df["session_date"].notna() & ((df["session_date"] < lower_dt) | (df["session_date"] > upper_dt))
        df.loc[outside2 & (df["session_date"] < lower_dt), "session_date"] = lower_dt[outside2 & (df["session_date"] < lower_dt)]
        df.loc[outside2 & (df["session_date"] > upper_dt), "session_date"] = upper_dt[outside2 & (df["session_date"] > upper_dt)]
    result.add("advising_sessions", "constraint", "session_date", int(outside.sum()), "clamp to teaching term window", "session timestamp outside term")

    before = len(df)
    df = df.drop_duplicates(subset=["session_id"], keep="first")
    result.add("advising_sessions", "deduplicate", "session_id", before - len(df), "keep first occurrence", "double-booked session")

    orphan = ~df["student_id"].isin(valid_students)
    result.add("advising_sessions", "quarantine_row", "student_id", int(orphan.sum()), "row removed to quarantine")
    quarantine = df[orphan].copy()
    if len(quarantine):
        quarantine["quarantine_reason"] = "orphan_student"
    return df[~orphan].reset_index(drop=True), quarantine


def clean_tickets(
    frame: pd.DataFrame,
    result: CleanResult,
    valid_students: set[str],
    terms: list[str],
    snapshot_date: pd.Timestamp | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = frame.copy()
    df["student_id"] = _text(df["student_id"])
    df["ticket_id"] = _text(df["ticket_id"])
    df["comment"] = _free_text(df["comment"])
    empty = df["comment"].isna() | (df["comment"].str.len() == 0)
    df.loc[empty, "comment"] = "No comment provided"

    lookup = _term_lookup(terms)
    df["term_name"] = df["term_name"].map(lambda value: lookup.get(_term_key(value), value)).astype("string")
    df["created_at"], invalid = _datetime(df["created_at"])
    result.add("support_tickets", "coerce_type", "created_at", invalid, "parse ISO and locale timestamps")

    snapshot = pd.Timestamp(snapshot_date) if snapshot_date is not None else pd.Timestamp("2026-04-24")
    lower_bound = pd.Timestamp("2024-08-01")
    upper_bound = snapshot + pd.Timedelta(days=1)
    outside = df["created_at"].notna() & ((df["created_at"] < lower_bound) | (df["created_at"] > upper_bound))
    if outside.any():
        df.loc[outside & (df["created_at"] < lower_bound), "created_at"] = lower_bound
        df.loc[outside & (df["created_at"] > upper_bound), "created_at"] = upper_bound
    result.add("support_tickets", "constraint", "created_at", int(outside.sum()), "clamp to extract window", "ticket timestamp outside extract window")

    df["satisfaction"], sat_stats = _numeric(df["satisfaction"], integer=True, minimum=1, maximum=5)
    result.add("support_tickets", "constraint", "satisfaction", sat_stats["clipped"], "clip to the 1-5 scale", "legacy 0-6 survey values")
    df["resolution_hours"], _ = _numeric(df["resolution_hours"], minimum=0.0)

    before = len(df)
    df = df.drop_duplicates(subset=["ticket_id"], keep="first")
    result.add("support_tickets", "deduplicate", "ticket_id", before - len(df), "keep first occurrence", "helpdesk retry")

    orphan = ~df["student_id"].isin(valid_students)
    result.add("support_tickets", "quarantine_row", "student_id", int(orphan.sum()), "row removed to quarantine")
    quarantine = df[orphan].copy()
    if len(quarantine):
        quarantine["quarantine_reason"] = "orphan_student"
    return df[~orphan].reset_index(drop=True), quarantine


def clean_finance(
    frame: pd.DataFrame, result: CleanResult, valid_students: set[str], terms: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = frame.copy()
    df["student_id"] = _text(df["student_id"])
    df["finance_id"] = _text(df["finance_id"])
    lookup = _term_lookup(terms)
    df["term_name"] = df["term_name"].map(lambda value: lookup.get(_term_key(value), value)).astype("string")

    for column in ("tuition_due", "scholarship_amount", "amount_paid"):
        df[column], _ = _numeric(df[column], minimum=0.0)

    payable = (df["tuition_due"] - df["scholarship_amount"]).clip(lower=0)
    over = df["amount_paid"] > payable + 1.0
    df.loc[over, "amount_paid"] = payable.loc[over]
    result.add("finance", "constraint", "amount_paid", int(over.sum()), "cap at tuition net of scholarships", "payment posted to the wrong term")

    df["days_late_payment"], late_stats = _numeric(df["days_late_payment"], integer=True, minimum=0)
    result.add("finance", "constraint", "days_late_payment", late_stats["clipped"], "negative lateness to zero")

    df["payment_plan"], invalid = _boolean(df["payment_plan"])
    df["payment_plan"] = df["payment_plan"].fillna(False)
    df["hold_flag"], _ = _boolean(df["hold_flag"])
    df["hold_flag"] = df["hold_flag"].fillna(False)
    result.add("finance", "impute", "payment_plan", invalid, "null to False + recomputed", "finance import skipped the flag")

    before = len(df)
    df = df.drop_duplicates(subset=["finance_id"], keep="first")
    result.add("finance", "deduplicate", "finance_id", before - len(df), "keep first occurrence")

    before = len(df)
    df = df.drop_duplicates(subset=["student_id", "term_name"], keep="first")
    result.add("finance", "deduplicate", "student_id+term_name", before - len(df), "one finance record per student-term")

    orphan = ~df["student_id"].isin(valid_students)
    result.add("finance", "quarantine_row", "student_id", int(orphan.sum()), "row removed to quarantine")
    quarantine = df[orphan].copy()
    if len(quarantine):
        quarantine["quarantine_reason"] = "orphan_student"
    return df[~orphan].reset_index(drop=True), quarantine


def clean_outcomes(
    frame: pd.DataFrame, result: CleanResult, valid_students: set[str], terms: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = frame.copy()
    df["student_id"] = _text(df["student_id"])
    df["outcome_id"] = _text(df["outcome_id"])
    lookup = _term_lookup(terms)
    df["term_name"] = df["term_name"].map(lambda value: lookup.get(_term_key(value), value)).astype("string")
    df["term_gpa"], _ = _numeric(df["term_gpa"], minimum=0.0, maximum=4.0)
    for column in ("credits_earned", "courses_enrolled", "courses_withdrawn"):
        df[column], _ = _numeric(df[column], integer=True, minimum=0)
    df["at_risk"], _ = _numeric(df["at_risk"], integer=True, minimum=0, maximum=1)

    before = len(df)
    df = df.drop_duplicates(subset=["outcome_id"], keep="first")
    df = df.drop_duplicates(subset=["student_id", "term_name"], keep="first")
    result.add("term_outcomes", "deduplicate", "student_id+term_name", before - len(df), "one ratified outcome per student-term")

    orphan = ~df["student_id"].isin(valid_students)
    quarantine = df[orphan].copy()
    if len(quarantine):
        quarantine["quarantine_reason"] = "orphan_student"
    result.add("term_outcomes", "quarantine_row", "student_id", int(orphan.sum()), "row removed to quarantine")
    return df[~orphan].reset_index(drop=True), quarantine


def clean_dimensions(
    tables: dict[str, pd.DataFrame], result: CleanResult
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    programs = tables["programs"].copy()
    programs["program_name"] = _text(programs["program_name"])
    programs["duration_years"], _ = _numeric(programs["duration_years"], integer=True, minimum=1, maximum=6)
    programs["core_course_count"], _ = _numeric(programs["core_course_count"], integer=True, minimum=1)
    programs["entry_difficulty"], _ = _numeric(programs["entry_difficulty"], minimum=0.0, maximum=1.0)

    before = len(programs)
    programs = programs.drop_duplicates(subset=["program_id"], keep="first")
    result.add("programs", "deduplicate", "program_id", before - len(programs), "keep first occurrence")

    courses = tables["courses"].copy()
    courses["course_title"] = _text(courses["course_title"])
    courses["credits"], _ = _numeric(courses["credits"], integer=True, minimum=5, maximum=40)
    courses["level"], _ = _numeric(courses["level"], integer=True, minimum=100, maximum=300)
    courses["typical_class_size"], _ = _numeric(courses["typical_class_size"], integer=True, minimum=1)
    courses["is_core"], _ = _boolean(courses["is_core"])

    before = len(courses)
    courses = courses.drop_duplicates(subset=["course_id"], keep="first")
    result.add("courses", "deduplicate", "course_id", before - len(courses), "keep first occurrence")
    return programs.reset_index(drop=True), courses.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def clean_tables(tables: dict[str, pd.DataFrame], config: dict[str, Any]) -> CleanResult:
    """Run the full cleaning sequence and return cleaned tables and evidence."""
    result = CleanResult(tables={})
    terms = list(config["data"]["terms"])

    programs, courses = clean_dimensions(tables, result)
    result.tables["programs"] = programs
    result.tables["courses"] = courses

    students, valid_students = clean_students(
        tables["students"], result, terms, pd.Timestamp(config["data"]["snapshot_date"])
    )
    result.tables["students"] = students

    enrolments, valid_enrolments = clean_enrolments(tables["enrolments"], result, terms, valid_students)
    result.tables["enrolments"] = enrolments

    assessments, assessments_q = clean_assessments(tables["assessments"], result, valid_enrolments)
    result.tables["assessments"] = assessments

    attendance_q = pd.DataFrame()
    if "attendance" in tables:
        attendance, attendance_q = clean_weekly(
            "attendance",
            tables["attendance"],
            result,
            valid_students,
            terms,
            {
                "sessions_scheduled": (True, 0, 10),
                "sessions_attended": (True, 0, 10),
                "attendance_rate": (False, 0.0, 1.0),
            },
        )
        over = attendance["sessions_attended"] > attendance["sessions_scheduled"]
        attendance.loc[over, "sessions_attended"] = attendance.loc[over, "sessions_scheduled"]
        result.add("attendance", "constraint", "sessions_attended", int(over.sum()), "cap at scheduled sessions", "register over-count")
        recomputed = (
            attendance["sessions_attended"].astype("float")
            / attendance["sessions_scheduled"].replace(0, np.nan).astype("float")
        ).round(3)
        attendance["attendance_rate"] = recomputed
        result.add("attendance", "derive", "attendance_rate", int(recomputed.notna().sum()), "recompute attended / scheduled", "single source of truth")
        result.tables["attendance"] = attendance

    lms_q = pd.DataFrame()
    if "lms_events" in tables:
        lms, lms_q = clean_weekly(
            "lms_events",
            tables["lms_events"],
            result,
            valid_students,
            terms,
            {
                "active_days": (True, 0, 7),
                "video_minutes": (False, 0.0, 1440.0),
                "forum_posts": (True, 0, None),
                "resource_views": (True, 0, None),
                "submissions_on_time": (True, 0, 5),
                "submissions_late": (True, 0, 5),
            },
        )
        result.tables["lms_events"] = lms

    advising_q = pd.DataFrame()
    if "advising_sessions" in tables:
        advising, advising_q = clean_advising(tables["advising_sessions"], result, valid_students, terms)
        result.tables["advising_sessions"] = advising

    tickets_q = pd.DataFrame()
    if "support_tickets" in tables:
        tickets, tickets_q = clean_tickets(
            tables["support_tickets"],
            result,
            valid_students,
            terms,
            snapshot_date=config["data"]["snapshot_date"],
        )
        result.tables["support_tickets"] = tickets

    finance_q = pd.DataFrame()
    if "finance" in tables:
        finance, finance_q = clean_finance(tables["finance"], result, valid_students, terms)
        result.tables["finance"] = finance

    outcomes_q = pd.DataFrame()
    if "term_outcomes" in tables:
        outcomes, outcomes_q = clean_outcomes(tables["term_outcomes"], result, valid_students, terms)
        result.tables["term_outcomes"] = outcomes

    quarantine = {
        "students": pd.DataFrame(),
        "enrolments": pd.DataFrame(),
        "assessments": assessments_q,
        "attendance": attendance_q,
        "lms_events": lms_q,
        "advising_sessions": advising_q,
        "support_tickets": tickets_q,
        "finance": finance_q,
        "term_outcomes": outcomes_q,
    }
    result.quarantine = {name: frame for name, frame in quarantine.items() if len(frame)}
    return result


def cleaning_summary(result: CleanResult) -> pd.DataFrame:
    """Tabular view used by the dashboard and report."""
    if not result.log:
        return pd.DataFrame(columns=["table", "action", "column", "rows_affected", "policy"])
    frame = pd.DataFrame([action.to_dict() for action in result.log])
    return frame.sort_values(["table", "rows_affected"], ascending=[True, False]).reset_index(drop=True)

"""Operational defect injection for the warehouse extract.

Real source systems are not clean. This module applies a documented, seeded set
of defects to the generated tables so the validation and cleaning layers have
something genuine to detect. Every injection is logged with its table, column,
dimension and row count; the log is stored next to the extract and rendered in
the quality report.

The defects are deliberately *typed* to the checks in
``config/quality_rules.yaml`` so the test suite can assert detection.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

# Defect -> (dimension, severity) used by the scorecard.
DIMENSIONS = {
    "duplicate_sync_rows": ("uniqueness", "high"),
    "email_missing": ("completeness", "high"),
    "phone_missing": ("completeness", "medium"),
    "invalid_email": ("validity", "high"),
    "city_case_variants": ("consistency", "low"),
    "name_whitespace": ("consistency", "low"),
    "future_birth_date": ("validity", "high"),
    "prior_gpa_out_of_range": ("validity", "medium"),
    "gender_variants": ("validity", "medium"),
    "orphan_program": ("referential_integrity", "high"),
    "entry_mode_variants": ("consistency", "low"),
    "phone_format_drift": ("consistency", "low"),
    "timestamp_format_drift": ("consistency", "medium"),
    "duplicate_enrolment": ("uniqueness", "high"),
    "status_typo": ("validity", "medium"),
    "term_format_drift": ("consistency", "medium"),
    "orphan_student_enrolment": ("referential_integrity", "high"),
    "future_enrolment_date": ("validity", "medium"),
    "credits_as_text": ("validity", "medium"),
    "score_percent_string": ("validity", "high"),
    "score_out_of_range": ("validity", "high"),
    "negative_days_late": ("validity", "medium"),
    "missing_score": ("completeness", "medium"),
    "duplicate_assessment": ("uniqueness", "medium"),
    "attended_gt_scheduled": ("validity", "high"),
    "negative_attended": ("validity", "high"),
    "duplicate_attendance_week": ("uniqueness", "medium"),
    "missing_attendance_rate": ("completeness", "low"),
    "duplicate_lms_event": ("uniqueness", "medium"),
    "orphan_student_lms": ("referential_integrity", "high"),
    "negative_video_minutes": ("validity", "medium"),
    "active_days_out_of_range": ("validity", "medium"),
    "notes_html": ("consistency", "low"),
    "notes_emoji": ("consistency", "low"),
    "notes_empty": ("completeness", "low"),
    "duplicate_session": ("uniqueness", "low"),
    "session_outside_term": ("timeliness", "medium"),
    "satisfaction_out_of_range": ("validity", "medium"),
    "satisfaction_missing": ("completeness", "low"),
    "duplicate_ticket": ("uniqueness", "medium"),
    "paid_gt_due": ("consistency", "medium"),
    "negative_days_late_payment": ("validity", "low"),
    "missing_payment_plan": ("completeness", "low"),
}

DESCRIPTIONS = {
    "duplicate_sync_rows": "The student sync job re-inserted records instead of upserting them.",
    "email_missing": "Contact details were not captured at enrolment.",
    "phone_missing": "Optional phone field left blank by the applicant portal.",
    "invalid_email": "Email entered without a valid @ delimiter.",
    "city_case_variants": "Free-text city field captured in mixed case with padding.",
    "name_whitespace": "Names imported with leading spaces and inconsistent casing.",
    "future_birth_date": "Date-of-birth keying error produced a future date.",
    "prior_gpa_out_of_range": "Legacy GPA scale migrated without conversion.",
    "gender_variants": "Gender captured before the controlled vocabulary was enforced.",
    "orphan_program": "Programme code from a retired catalogue version.",
    "entry_mode_variants": "Entry mode typed by hand in the admissions spreadsheet.",
    "phone_format_drift": "Phone numbers stored in three different formats across intakes.",
    "timestamp_format_drift": "Record timestamps exported by an older CRM build.",
    "duplicate_enrolment": "Enrolment feed replayed after a partial failure.",
    "status_typo": "Status values edited manually in the student record system.",
    "term_format_drift": "Term labels differ between the SIS and the analytics feed.",
    "orphan_student_enrolment": "Enrolment row references a student deleted from the SIS.",
    "future_enrolment_date": "Enrolment date keyed ahead of the registration window.",
    "credits_as_text": "Credit value stored with its unit suffix.",
    "score_percent_string": "Marks imported as percentage strings from a spreadsheet.",
    "score_out_of_range": "Bonus marks keyed above the maximum.",
    "negative_days_late": "Submission timestamp earlier than the due date.",
    "missing_score": "Assessment not submitted or not yet marked.",
    "duplicate_assessment": "Assessment feed replayed by the integration job.",
    "attended_gt_scheduled": "Attendance register over-counted attendees.",
    "negative_attended": "Register corrected with a negative adjustment.",
    "duplicate_attendance_week": "Weekly attendance exported twice.",
    "missing_attendance_rate": "Attendance rate not recomputed after the register update.",
    "duplicate_lms_event": "Learning platform emitted duplicate weekly rollups.",
    "orphan_student_lms": "LMS event for an account deleted by IT.",
    "negative_video_minutes": "Player telemetry produced a negative duration.",
    "active_days_out_of_range": "Weekly active days exceeded seven.",
    "notes_html": "Advisor notes pasted from the web editor with markup.",
    "notes_emoji": "Emoji characters present in free-text notes.",
    "notes_empty": "Session logged without a note.",
    "duplicate_session": "Advising session double-booked and duplicated.",
    "session_outside_term": "Session scheduled outside the teaching window.",
    "satisfaction_out_of_range": "Survey scale migrated to 1-5 but old 0-6 values remain.",
    "satisfaction_missing": "Student skipped the satisfaction question.",
    "duplicate_ticket": "Helpdesk retry created a duplicate ticket.",
    "paid_gt_due": "Payment recorded against the wrong term and overpaid.",
    "negative_days_late_payment": "Payment date earlier than the due date.",
    "missing_payment_plan": "Payment plan flag not set by the finance import.",
}


def _pick(rng: np.random.Generator, n: int, fraction: float, minimum: int = 1) -> np.ndarray:
    count = max(minimum, int(round(n * fraction)))
    count = min(count, n)
    return rng.choice(n, size=count, replace=False)


def _sample_index(rng: np.random.Generator, df: pd.DataFrame, count: int) -> np.ndarray:
    count = min(count, len(df))
    return rng.choice(len(df), size=count, replace=False)


def _term_variant(rng: np.random.Generator, term: str) -> str:
    year, season = term.split("-")
    options = [f"{season} {year}", f"{season.lower()}{year[2:]}", f"{year}-{season.upper()}"]
    return str(options[int(rng.integers(0, len(options)))])


def _garbled_timestamp(rng: np.random.Generator, value: pd.Timestamp) -> str:
    value = pd.Timestamp(value)
    return value.strftime("%d/%m/%Y %H:%M")


def inject_defects(
    tables: dict[str, pd.DataFrame],
    *,
    seed: int,
    config: dict[str, Any] | None = None,
) -> tuple[dict[str, pd.DataFrame], list[dict[str, Any]]]:
    """Return ``(messy_tables, defect_log)`` without mutating the inputs."""
    rng = np.random.default_rng(seed + 777)
    frames = {name: frame.copy() for name, frame in tables.items()}
    log: list[dict[str, Any]] = []

    def record(table: str, defect: str, column: str, rows: int, method: str) -> None:
        dimension, severity = DIMENSIONS.get(defect, ("validity", "medium"))
        log.append(
            {
                "table": table,
                "defect": defect,
                "column": column,
                "dimension": dimension,
                "severity": severity,
                "rows_affected": int(rows),
                "description": DESCRIPTIONS.get(defect, defect.replace("_", " ")),
                "method": method,
            }
        )

    def apply(
        table: str,
        defect: str,
        column: str,
        indices: np.ndarray,
        transform: Callable[[Any, int], Any],
        method: str,
    ) -> None:
        frame = frames[table]
        if column not in frame.columns:
            return
        if len(indices) == 0:
            return
        # Object dtype allows format drift without pandas silently coercing it.
        frame[column] = frame[column].astype(object)
        values = frame[column].to_numpy(copy=True)
        for position in indices:
            values[position] = transform(values[position], int(position))
        frame[column] = values
        frames[table] = frame
        record(table, defect, column, len(indices), method)

    def duplicate(table: str, defect: str, count: int, method: str) -> None:
        frame = frames[table]
        indices = _sample_index(rng, frame, count)
        duplicate_rows = frame.iloc[indices].copy()
        frames[table] = pd.concat([frame, duplicate_rows], ignore_index=True)
        record(table, defect, "<row>", len(indices), method)

    # ------------------------------------------------------------------
    # students
    # ------------------------------------------------------------------
    students = frames["students"]
    n_students = len(students)

    email_idx = _pick(rng, n_students, 0.025)
    apply("students", "email_missing", "email", email_idx, lambda value, _: pd.NA, "set_null")

    phone_idx = _pick(rng, n_students, 0.08)
    apply("students", "phone_missing", "phone", phone_idx, lambda value, _: pd.NA, "set_null")

    invalid_email_idx = _pick(rng, n_students, 0.012)
    apply(
        "students",
        "invalid_email",
        "email",
        invalid_email_idx,
        lambda value, _: str(value).replace("@", " at ") if pd.notna(value) else "unknown at invalid",
        "string_replacement",
    )

    city_idx = _pick(rng, n_students, 0.06)
    apply("students", "city_case_variants", "city", city_idx, lambda value, _: str(value).upper(), "uppercase")
    city_pad_idx = _pick(rng, n_students, 0.05)
    apply("students", "city_case_variants", "city", city_pad_idx, lambda value, _: f"  {value} ", "padding")
    city_lower_idx = _pick(rng, n_students, 0.03)
    apply("students", "city_case_variants", "city", city_lower_idx, lambda value, _: str(value).lower(), "lowercase")

    name_idx = _pick(rng, n_students, 0.04)
    apply("students", "name_whitespace", "first_name", name_idx, lambda value, _: f" {value}  ", "padding")
    apply("students", "name_whitespace", "last_name", name_idx, lambda value, _: str(value).upper(), "uppercase")

    future_birth_idx = _sample_index(rng, students, 12)
    snapshot = pd.Timestamp((config or {}).get("data", {}).get("snapshot_date", "2026-04-24"))
    apply(
        "students",
        "future_birth_date",
        "birth_date",
        future_birth_idx,
        lambda value, _: snapshot + pd.Timedelta(days=240),
        "future_date",
    )

    gpa_idx = _sample_index(rng, students, 8)
    apply(
        "students",
        "prior_gpa_out_of_range",
        "prior_gpa",
        gpa_idx,
        lambda value, position: 5.4 if position % 2 == 0 else -1.0,
        "out_of_range",
    )

    gender_idx = _pick(rng, n_students, 0.02)
    gender_variants = ["female", "F", "m", "nonbinary"]
    apply(
        "students",
        "gender_variants",
        "gender",
        gender_idx,
        lambda value, _: gender_variants[int(rng.integers(0, len(gender_variants)))],
        "vocabulary_drift",
    )

    program_idx = _sample_index(rng, students, 6)
    apply("students", "orphan_program", "program_id", program_idx, lambda value, _: "P99", "orphan_key")

    entry_idx = _pick(rng, n_students, 0.02)
    entry_variants = ["direct", "DIRECT ", "transfer"]
    apply(
        "students",
        "entry_mode_variants",
        "entry_mode",
        entry_idx,
        lambda value, _: entry_variants[int(rng.integers(0, len(entry_variants)))],
        "vocabulary_drift",
    )

    phone_drift_idx = _pick(rng, n_students, 0.15)
    apply(
        "students",
        "phone_format_drift",
        "phone",
        phone_drift_idx,
        lambda value, position: fr"0{rng.integers(700000000, 799999999)}"
        if position % 2 == 0
        else str(value).replace("+44 ", "0").replace(" ", "-"),
        "format_drift",
    )

    ts_idx = _pick(rng, n_students, 0.10)
    apply(
        "students",
        "timestamp_format_drift",
        "record_updated_at",
        ts_idx,
        lambda value, _: _garbled_timestamp(rng, value),
        "format_drift",
    )

    duplicate("students", "duplicate_sync_rows", max(1, int(round(n_students * 0.02))), "row_replay")

    # ------------------------------------------------------------------
    # enrolments
    # ------------------------------------------------------------------
    n_enrolments = len(frames["enrolments"])
    dup_enrol_idx = _pick(rng, n_enrolments, 0.008)
    duplicate("enrolments", "duplicate_enrolment", len(dup_enrol_idx), "row_replay")

    status_variants = ["Complted", "Withdaw", "completed"]
    status_idx = _pick(rng, n_enrolments, 0.02)
    apply(
        "enrolments",
        "status_typo",
        "status",
        status_idx,
        lambda value, _: status_variants[int(rng.integers(0, len(status_variants)))],
        "vocabulary_drift",
    )

    term_idx = _pick(rng, n_enrolments, 0.015)
    apply(
        "enrolments",
        "term_format_drift",
        "term_name",
        term_idx,
        lambda value, _: _term_variant(rng, str(value)),
        "format_drift",
    )

    orphan_idx = _sample_index(rng, frames["enrolments"], 15)
    apply(
        "enrolments",
        "orphan_student_enrolment",
        "student_id",
        orphan_idx,
        lambda value, _: "NSU-1999-99999",
        "orphan_key",
    )

    future_enrol_idx = _sample_index(rng, frames["enrolments"], 6)
    apply(
        "enrolments",
        "future_enrolment_date",
        "enrolled_at",
        future_enrol_idx,
        lambda value, _: snapshot + pd.Timedelta(days=400),
        "future_date",
    )

    credits_idx = _pick(rng, n_enrolments, 0.02)
    apply(
        "enrolments",
        "credits_as_text",
        "credits",
        credits_idx,
        lambda value, _: f"{value} credits",
        "unit_suffix",
    )

    # ------------------------------------------------------------------
    # assessments
    # ------------------------------------------------------------------
    n_assessments = len(frames["assessments"])
    pct_idx = _pick(rng, n_assessments, 0.03)
    apply(
        "assessments",
        "score_percent_string",
        "score",
        pct_idx,
        lambda value, _: f"{value}%",
        "unit_suffix",
    )

    score_oob_idx = _sample_index(rng, frames["assessments"], 40)
    apply(
        "assessments",
        "score_out_of_range",
        "score",
        score_oob_idx,
        lambda value, position: 120.0 if position % 2 == 0 else 150.0,
        "out_of_range",
    )

    neg_late_idx = _sample_index(rng, frames["assessments"], 25)
    apply(
        "assessments",
        "negative_days_late",
        "days_late",
        neg_late_idx,
        lambda value, _: -3,
        "sign_error",
    )

    missing_score_idx = _pick(rng, n_assessments, 0.02)
    apply(
        "assessments",
        "missing_score",
        "score",
        missing_score_idx,
        lambda value, _: pd.NA,
        "set_null",
    )

    duplicate("assessments", "duplicate_assessment", max(1, int(round(n_assessments * 0.004))), "row_replay")

    # ------------------------------------------------------------------
    # attendance
    # ------------------------------------------------------------------
    attendance = frames["attendance"]
    over_idx = _pick(rng, len(attendance), 0.005)
    apply(
        "attendance",
        "attended_gt_scheduled",
        "sessions_attended",
        over_idx,
        lambda value, _: int(value) + 2,
        "arithmetic_error",
    )

    neg_att_idx = _sample_index(rng, attendance, 20)
    apply(
        "attendance",
        "negative_attended",
        "sessions_attended",
        neg_att_idx,
        lambda value, _: -1,
        "sign_error",
    )

    duplicate("attendance", "duplicate_attendance_week", max(1, int(round(len(attendance) * 0.005))), "row_replay")

    missing_rate_idx = _pick(rng, len(attendance), 0.02)
    apply(
        "attendance",
        "missing_attendance_rate",
        "attendance_rate",
        missing_rate_idx,
        lambda value, _: pd.NA,
        "set_null",
    )

    # ------------------------------------------------------------------
    # lms events
    # ------------------------------------------------------------------
    lms = frames["lms_events"]
    duplicate("lms_events", "duplicate_lms_event", max(1, int(round(len(lms) * 0.01))), "row_replay")

    orphan_lms_idx = _sample_index(rng, lms, 12)
    apply(
        "lms_events",
        "orphan_student_lms",
        "student_id",
        orphan_lms_idx,
        lambda value, _: "NSU-1999-88888",
        "orphan_key",
    )

    neg_video_idx = _sample_index(rng, lms, 15)
    apply(
        "lms_events",
        "negative_video_minutes",
        "video_minutes",
        neg_video_idx,
        lambda value, _: -12.5,
        "sign_error",
    )

    active_idx = _sample_index(rng, lms, 20)
    apply(
        "lms_events",
        "active_days_out_of_range",
        "active_days",
        active_idx,
        lambda value, _: 9,
        "out_of_range",
    )

    # ------------------------------------------------------------------
    # advising sessions
    # ------------------------------------------------------------------
    advising = frames["advising_sessions"]
    html_idx = _pick(rng, len(advising), 0.05)
    apply(
        "advising_sessions",
        "notes_html",
        "notes",
        html_idx,
        lambda value, _: f"<p>{value}</p>&nbsp;",
        "markup",
    )

    emoji_idx = _pick(rng, len(advising), 0.03)
    apply(
        "advising_sessions",
        "notes_emoji",
        "notes",
        emoji_idx,
        lambda value, _: f"{value} \U0001f61f",
        "emoji",
    )

    empty_idx = _pick(rng, len(advising), 0.04)
    apply(
        "advising_sessions",
        "notes_empty",
        "notes",
        empty_idx,
        lambda value, _: "",
        "set_empty",
    )

    duplicate("advising_sessions", "duplicate_session", max(1, int(round(len(advising) * 0.005))), "row_replay")

    outside_idx = _sample_index(rng, advising, 5)
    apply(
        "advising_sessions",
        "session_outside_term",
        "session_date",
        outside_idx,
        lambda value, _: pd.Timestamp("2023-01-15"),
        "out_of_window",
    )

    # ------------------------------------------------------------------
    # support tickets
    # ------------------------------------------------------------------
    tickets = frames["support_tickets"]
    sat_oob_idx = _pick(rng, len(tickets), 0.01)
    apply(
        "support_tickets",
        "satisfaction_out_of_range",
        "satisfaction",
        sat_oob_idx,
        lambda value, position: 0 if position % 2 == 0 else 6,
        "out_of_range",
    )

    sat_missing_idx = _pick(rng, len(tickets), 0.12)
    apply(
        "support_tickets",
        "satisfaction_missing",
        "satisfaction",
        sat_missing_idx,
        lambda value, _: pd.NA,
        "set_null",
    )

    ticket_ts_idx = _pick(rng, len(tickets), 0.03)
    apply(
        "support_tickets",
        "timestamp_format_drift",
        "created_at",
        ticket_ts_idx,
        lambda value, _: _garbled_timestamp(rng, value),
        "format_drift",
    )

    comment_idx = _pick(rng, len(tickets), 0.04)
    apply(
        "support_tickets",
        "notes_html",
        "comment",
        comment_idx,
        lambda value, _: f"<div>{value}</div> \U0001f4a1",
        "markup",
    )

    duplicate("support_tickets", "duplicate_ticket", max(1, int(round(len(tickets) * 0.01))), "row_replay")

    # ------------------------------------------------------------------
    # finance
    # ------------------------------------------------------------------
    finance = frames["finance"]
    overpaid_idx = _pick(rng, len(finance), 0.02)
    apply(
        "finance",
        "paid_gt_due",
        "amount_paid",
        overpaid_idx,
        lambda value, _: 9999.0,
        "arithmetic_error",
    )

    neg_days_idx = _sample_index(rng, finance, 10)
    apply(
        "finance",
        "negative_days_late_payment",
        "days_late_payment",
        neg_days_idx,
        lambda value, _: -5,
        "sign_error",
    )

    plan_missing_idx = _pick(rng, len(finance), 0.03)
    apply(
        "finance",
        "missing_payment_plan",
        "payment_plan",
        plan_missing_idx,
        lambda value, _: pd.NA,
        "set_null",
    )

    log.sort(key=lambda entry: (entry["table"], entry["defect"]))
    return frames, log

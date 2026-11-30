"""Feature contract for the student-term risk model.

The feature table is one row per ``student_id x term_name``. Every feature is
knowable at the week-6 census date; current-term outcomes are never inputs.
The contract lists the groups explicitly so the report, dashboard and model
card can describe the model without re-deriving it from code.
"""

from __future__ import annotations

from typing import Any

#: Groups shown in the dashboard and model card.
FEATURE_GROUPS: dict[str, list[str]] = {
    "Prior attainment": [
        "prior_gpa",
        "age_at_entry",
        "is_international",
        "first_generation",
        "has_disability",
    ],
    "Programme": [
        "entry_difficulty",
        "core_course_count",
        "duration_years",
        "program_level",
        "faculty",
    ],
    "Term context": [
        "term_index",
        "study_term",
        "is_first_term",
        "is_fall",
    ],
    "Registration": [
        "n_courses",
        "total_credits",
        "n_core",
        "core_ratio",
        "mean_class_size",
    ],
    "Early assessment": [
        "early_assessment_count",
        "early_mark_mean",
        "early_mark_min",
        "early_mark_std",
        "early_mark_weighted",
        "early_late_rate",
        "early_completion",
    ],
    "Attendance": [
        "att_mean",
        "att_min",
        "att_std",
        "att_trend",
        "att_sessions_attended",
        "att_sessions_scheduled",
    ],
    "LMS engagement": [
        "lms_active_days_mean",
        "lms_video_minutes_mean",
        "lms_forum_posts_total",
        "lms_resource_views_total",
        "lms_on_time_total",
        "lms_late_total",
        "lms_engagement_index",
        "lms_trend",
    ],
    "Advising": [
        "advising_count",
        "advising_minutes",
        "advising_academic",
        "advising_attendance",
        "advising_financial",
        "advising_personal",
    ],
    "Support tickets": [
        "ticket_count",
        "ticket_urgent",
        "ticket_wellbeing",
        "ticket_finance",
        "ticket_satisfaction_mean",
        "ticket_resolution_mean",
    ],
    "Finance": [
        "tuition_due",
        "scholarship_amount",
        "amount_paid",
        "balance",
        "balance_ratio",
        "hold_flag",
        "days_late_payment",
        "payment_plan",
    ],
    "History": [
        "has_prior_term",
        "prior_term_gpa",
        "prior_at_risk",
        "prior_withdrawn",
        "prior_credits_earned",
    ],
}

CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "entry_mode",
    "scholarship",
    "accommodation",
    "region",
    "faculty",
    "program_level",
]

BOOLEAN_FEATURES: list[str] = [
    "is_international",
    "first_generation",
    "has_disability",
    "is_first_term",
    "is_fall",
    "hold_flag",
    "payment_plan",
    "has_prior_term",
    "prior_at_risk",
]

ID_COLUMNS: list[str] = ["student_id", "term_name", "program_id", "term_index"]
TARGET_COLUMN = "at_risk"
ANALYSIS_COLUMNS: list[str] = ["term_gpa", "label_reason", "credits_earned", "courses_withdrawn"]

#: Features that would leak the current-term label and must never be used.
FORBIDDEN_FEATURES: dict[str, str] = {
    "at_risk": "Target label",
    "term_gpa": "End-of-term GPA",
    "credits_earned": "End-of-term outcome",
    "courses_withdrawn": "End-of-term outcome",
    "label_reason": "Derived from the label",
    "risk_band": "Derived from the label",
    "outcome_id": "Label-store identifier",
    "final": "Post-census assessment",
}

#: The prediction cutoff: week 6 of a 14-week term.
CENSUS_WEEK = 6


def all_features() -> list[str]:
    return [feature for group in FEATURE_GROUPS.values() for feature in group]


def numeric_features() -> list[str]:
    categorical = set(CATEGORICAL_FEATURES)
    return [feature for feature in all_features() if feature not in categorical]


def feature_dictionary() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group, features in FEATURE_GROUPS.items():
        for feature in features:
            rows.append(
                {
                    "group": group,
                    "feature": feature,
                    "type": "categorical" if feature in CATEGORICAL_FEATURES else (
                        "boolean" if feature in BOOLEAN_FEATURES else "numeric"
                    ),
                }
            )
    return rows


def assert_no_leakage(columns: list[str]) -> None:
    """Raise if a feature name is a known current-term leak."""
    offenders = [column for column in columns if column in FORBIDDEN_FEATURES]
    if offenders:
        reasons = {column: FORBIDDEN_FEATURES[column] for column in offenders}
        raise ValueError(f"Leakage guard blocked columns: {reasons}")

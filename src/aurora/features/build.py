"""Build the student-term feature table used for modelling and monitoring.

Grain: one row per ``student_id x term_name``.
Cutoff: week 6 (census). Only data timetabled or recorded on or before the
census date enters the features. Current-term outcomes never do.

The builder is deterministic and side-effect free: it takes cleaned tables and
returns a frame plus a manifest describing the feature contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from aurora.features.contract import (
    ANALYSIS_COLUMNS,
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    CENSUS_WEEK,
    FEATURE_GROUPS,
    TARGET_COLUMN,
    all_features,
    assert_no_leakage,
)


def _num(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype("Float64")
    return pd.to_numeric(series, errors="coerce")


def _flags(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean").fillna(False).astype(int)
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map({"true": 1, "false": 0, "1": 1, "0": 0, "yes": 1, "no": 0})
        .fillna(0)
        .astype(int)
    )


def _cutoffs(enrolments: pd.DataFrame) -> pd.DataFrame:
    frame = enrolments[["student_id", "term_name", "census_date"]].copy()
    frame["census_date"] = pd.to_datetime(frame["census_date"], errors="coerce")
    return frame.groupby(["student_id", "term_name"], as_index=False)["census_date"].min()


@dataclass
class FeatureResult:
    frame: pd.DataFrame
    feature_columns: list[str]
    categorical_columns: list[str]
    numeric_columns: list[str]
    groups: dict[str, list[str]] = field(default_factory=lambda: dict(FEATURE_GROUPS))
    meta: dict[str, Any] = field(default_factory=dict)

    def to_manifest(self) -> dict[str, Any]:
        return {
            "rows": int(len(self.frame)),
            "feature_columns": self.feature_columns,
            "categorical_columns": self.categorical_columns,
            "numeric_columns": self.numeric_columns,
            "groups": self.groups,
            "census_week": CENSUS_WEEK,
            **self.meta,
        }


def build_features(tables: dict[str, pd.DataFrame], config: dict[str, Any]) -> FeatureResult:
    terms = list(config["data"]["terms"])
    term_index = {term: index for index, term in enumerate(terms)}
    census_week = int(config["data"]["census_week"])

    outcomes = tables["term_outcomes"].copy()
    outcomes[TARGET_COLUMN] = _num(outcomes[TARGET_COLUMN]).fillna(0).astype(int)
    spine = outcomes[
        ["student_id", "term_name", TARGET_COLUMN, *ANALYSIS_COLUMNS]
    ].copy()

    students = tables["students"][
        [
            "student_id",
            "gender",
            "entry_term",
            "entry_mode",
            "scholarship",
            "accommodation",
            "region",
            "is_international",
            "first_generation",
            "has_disability",
            "prior_gpa",
            "age_at_entry",
            "program_id",
        ]
    ].copy()
    spine = spine.merge(students, on="student_id", how="left")

    programs = tables["programs"][
        ["program_id", "faculty", "level", "duration_years", "core_course_count", "entry_difficulty"]
    ].rename(columns={"level": "program_level"})
    spine = spine.merge(programs, on="program_id", how="left")

    # -- term context ------------------------------------------------------
    spine["term_index"] = spine["term_name"].map(term_index).astype("Int64")
    entry_index = spine["entry_term"].map(term_index).astype("Int64")
    spine["study_term"] = (spine["term_index"] - entry_index).clip(lower=0)
    spine["is_first_term"] = (spine["study_term"] == 0).astype(int)
    spine["is_fall"] = spine["term_name"].astype(str).str.endswith("Fall").astype(int)

    # -- enrolments --------------------------------------------------------
    enrolments = tables["enrolments"].copy()
    enrolments["credits"] = _num(enrolments["credits"])
    enrolments["is_core_flag"] = _flags(enrolments["is_core"])
    courses = tables["courses"][["course_id", "typical_class_size"]].copy()
    courses["typical_class_size"] = _num(courses["typical_class_size"])
    enrolments = enrolments.merge(courses, on="course_id", how="left")

    registration = enrolments.groupby(["student_id", "term_name"], as_index=False).agg(
        n_courses=("enrolment_id", "nunique"),
        total_credits=("credits", "sum"),
        n_core=("is_core_flag", "sum"),
        mean_class_size=("typical_class_size", "mean"),
    )
    registration["core_ratio"] = (registration["n_core"] / registration["n_courses"].clip(lower=1)).round(4)
    spine = spine.merge(registration, on=["student_id", "term_name"], how="left")

    # -- pre-census assessments -------------------------------------------
    assessments = tables["assessments"].merge(
        enrolments[["enrolment_id", "student_id", "term_name"]], on="enrolment_id", how="inner"
    )
    assessments = assessments[_num(assessments["week"]) <= census_week].copy()
    assessments["mark"] = (_num(assessments["score"]) / _num(assessments["max_score"]) * 100).clip(0, 100)
    assessments["weight"] = _num(assessments["weight"])
    assessments["late"] = (_num(assessments["days_late"]).fillna(0) > 0).astype(int)
    assessments["present"] = _num(assessments["score"]).notna().astype(int)
    assessments["weighted_mark"] = assessments["mark"] * assessments["weight"]

    early = assessments.groupby(["student_id", "term_name"], as_index=False).agg(
        early_assessment_count=("present", "sum"),
        early_mark_mean=("mark", "mean"),
        early_mark_min=("mark", "min"),
        early_mark_std=("mark", "std"),
        early_late_rate=("late", "mean"),
        early_weighted_total=("weighted_mark", "sum"),
        early_weight=("weight", "sum"),
    )
    early["early_mark_weighted"] = (early["early_weighted_total"] / early["early_weight"].replace(0, np.nan)).round(3)
    early = early.drop(columns=["early_weighted_total", "early_weight"])
    spine = spine.merge(early, on=["student_id", "term_name"], how="left")
    expected = spine["n_courses"].fillna(0) * 2.0  # quiz + assignment before census
    spine["early_completion"] = (spine["early_assessment_count"].fillna(0) / expected.replace(0, np.nan)).clip(0, 1)
    spine["early_assessment_count"] = spine["early_assessment_count"].fillna(0)
    spine["early_late_rate"] = spine["early_late_rate"].fillna(0)
    spine["early_completion"] = spine["early_completion"].fillna(0)

    # -- attendance --------------------------------------------------------
    attendance = tables["attendance"].copy()
    attendance["week"] = _num(attendance["week"])
    attendance["rate"] = _num(attendance["attendance_rate"])
    attendance["attended"] = _num(attendance["sessions_attended"])
    attendance["scheduled"] = _num(attendance["sessions_scheduled"])
    attendance = attendance[attendance["week"] <= census_week]
    att = attendance.groupby(["student_id", "term_name"], as_index=False).agg(
        att_mean=("rate", "mean"),
        att_min=("rate", "min"),
        att_std=("rate", "std"),
        att_sessions_attended=("attended", "sum"),
        att_sessions_scheduled=("scheduled", "sum"),
    )
    att_early = (
        attendance[attendance["week"] <= 2]
        .groupby(["student_id", "term_name"], as_index=False)["rate"]
        .mean()
        .rename(columns={"rate": "att_early"})
    )
    att_late = (
        attendance[attendance["week"] >= 5]
        .groupby(["student_id", "term_name"], as_index=False)["rate"]
        .mean()
        .rename(columns={"rate": "att_late"})
    )
    att = att.merge(att_early, on=["student_id", "term_name"], how="left").merge(
        att_late, on=["student_id", "term_name"], how="left"
    )
    att["att_trend"] = (att["att_late"] - att["att_early"]).round(4)
    att = att.drop(columns=["att_early", "att_late"])
    spine = spine.merge(att, on=["student_id", "term_name"], how="left")

    # -- LMS engagement ----------------------------------------------------
    lms = tables["lms_events"].copy()
    lms["week"] = _num(lms["week"])
    for column in (
        "active_days",
        "video_minutes",
        "forum_posts",
        "resource_views",
        "submissions_on_time",
        "submissions_late",
    ):
        lms[column] = _num(lms[column])
    lms = lms[lms["week"] <= census_week]
    lms_agg = lms.groupby(["student_id", "term_name"], as_index=False).agg(
        lms_active_days_mean=("active_days", "mean"),
        lms_video_minutes_mean=("video_minutes", "mean"),
        lms_forum_posts_total=("forum_posts", "sum"),
        lms_resource_views_total=("resource_views", "sum"),
        lms_on_time_total=("submissions_on_time", "sum"),
        lms_late_total=("submissions_late", "sum"),
    )
    lms_agg["lms_engagement_index"] = (lms_agg["lms_active_days_mean"] / 7.0).round(4)
    lms_early = (
        lms[lms["week"] <= 2]
        .groupby(["student_id", "term_name"], as_index=False)["active_days"]
        .mean()
        .rename(columns={"active_days": "lms_early"})
    )
    lms_late = (
        lms[lms["week"] >= 5]
        .groupby(["student_id", "term_name"], as_index=False)["active_days"]
        .mean()
        .rename(columns={"active_days": "lms_late"})
    )
    lms_agg = lms_agg.merge(lms_early, on=["student_id", "term_name"], how="left").merge(
        lms_late, on=["student_id", "term_name"], how="left"
    )
    lms_agg["lms_trend"] = (lms_agg["lms_late"] - lms_agg["lms_early"]).round(4)
    lms_agg = lms_agg.drop(columns=["lms_early", "lms_late"])
    spine = spine.merge(lms_agg, on=["student_id", "term_name"], how="left")

    # -- advising (before census) -----------------------------------------
    cutoffs = _cutoffs(tables["enrolments"])
    advising = tables["advising_sessions"].merge(cutoffs, on=["student_id", "term_name"], how="left")
    advising["session_date"] = pd.to_datetime(advising["session_date"], errors="coerce")
    advising = advising[advising["session_date"] <= advising["census_date"]].copy()
    advising["minutes"] = _num(advising["duration_min"])
    for reason in ("Academic", "Attendance", "Financial", "Personal"):
        advising[f"advising_{reason.lower()}"] = (advising["reason"] == reason).astype(int)
    adv = advising.groupby(["student_id", "term_name"], as_index=False).agg(
        advising_count=("session_id", "count"),
        advising_minutes=("minutes", "sum"),
        advising_academic=("advising_academic", "sum"),
        advising_attendance=("advising_attendance", "sum"),
        advising_financial=("advising_financial", "sum"),
        advising_personal=("advising_personal", "sum"),
    )
    spine = spine.merge(adv, on=["student_id", "term_name"], how="left")

    # -- support tickets (before census) ----------------------------------
    tickets = tables["support_tickets"].merge(cutoffs, on=["student_id", "term_name"], how="left")
    tickets["created_at"] = pd.to_datetime(tickets["created_at"], errors="coerce")
    tickets = tickets[tickets["created_at"] <= tickets["census_date"]].copy()
    tickets["urgent"] = tickets["priority"].isin(["High", "Urgent"]).astype(int)
    tickets["wellbeing"] = (tickets["category"] == "Wellbeing").astype(int)
    tickets["finance"] = (tickets["category"] == "Finance").astype(int)
    tickets["satisfaction"] = _num(tickets["satisfaction"])
    tickets["resolution_hours"] = _num(tickets["resolution_hours"])
    tix = tickets.groupby(["student_id", "term_name"], as_index=False).agg(
        ticket_count=("ticket_id", "count"),
        ticket_urgent=("urgent", "sum"),
        ticket_wellbeing=("wellbeing", "sum"),
        ticket_finance=("finance", "sum"),
        ticket_satisfaction_mean=("satisfaction", "mean"),
        ticket_resolution_mean=("resolution_hours", "mean"),
    )
    spine = spine.merge(tix, on=["student_id", "term_name"], how="left")

    # -- finance -----------------------------------------------------------
    finance = tables["finance"].copy()
    for column in ("tuition_due", "scholarship_amount", "amount_paid", "days_late_payment"):
        finance[column] = _num(finance[column])
    finance["balance"] = (finance["tuition_due"] - finance["scholarship_amount"] - finance["amount_paid"]).clip(lower=0)
    payable = (finance["tuition_due"] - finance["scholarship_amount"]).clip(lower=1)
    finance["balance_ratio"] = (finance["balance"] / payable).clip(0, 1)
    finance["hold_flag"] = _flags(finance["hold_flag"])
    finance["payment_plan"] = _flags(finance["payment_plan"])
    fin = finance[
        [
            "student_id",
            "term_name",
            "tuition_due",
            "scholarship_amount",
            "amount_paid",
            "balance",
            "balance_ratio",
            "hold_flag",
            "days_late_payment",
            "payment_plan",
        ]
    ]
    spine = spine.merge(fin, on=["student_id", "term_name"], how="left")

    # -- prior-term history ------------------------------------------------
    # For a row in term T we look up the *same student's* outcome in term T-1.
    # Shifting the history forward and joining on the current term would attach
    # the following term's GPA, which is future information and would leak.
    history = outcomes[
        ["student_id", "term_name", "term_gpa", TARGET_COLUMN, "courses_withdrawn", "credits_earned"]
    ].rename(
        columns={
            "term_name": "prior_term_name",
            "term_gpa": "prior_term_gpa",
            TARGET_COLUMN: "prior_at_risk",
            "courses_withdrawn": "prior_withdrawn",
            "credits_earned": "prior_credits_earned",
        }
    )
    spine["prior_term_name"] = spine["term_index"].map(
        lambda index: terms[int(index) - 1] if pd.notna(index) and int(index) >= 1 else None
    )
    spine = spine.merge(history, on=["student_id", "prior_term_name"], how="left")
    spine = spine.drop(columns=["prior_term_name"])
    spine["has_prior_term"] = spine["prior_term_gpa"].notna().astype(int)

    # -- finalisation ------------------------------------------------------
    for feature in all_features():
        if feature not in spine.columns:
            spine[feature] = np.nan

    count_columns = [
        "early_assessment_count",
        "att_sessions_attended",
        "att_sessions_scheduled",
        "lms_forum_posts_total",
        "lms_resource_views_total",
        "lms_on_time_total",
        "lms_late_total",
        "advising_count",
        "advising_minutes",
        "advising_academic",
        "advising_attendance",
        "advising_financial",
        "advising_personal",
        "ticket_count",
        "ticket_urgent",
        "ticket_wellbeing",
        "ticket_finance",
    ]
    spine[count_columns] = spine[count_columns].fillna(0.0)
    flag_columns = [
        "is_international",
        "first_generation",
        "has_disability",
        "is_first_term",
        "is_fall",
        "hold_flag",
        "payment_plan",
        "has_prior_term",
        "prior_at_risk",
        "prior_withdrawn",
    ]
    spine[flag_columns] = spine[flag_columns].fillna(0).astype(int)

    feature_columns = all_features()
    assert_no_leakage(feature_columns)

    categorical = [column for column in CATEGORICAL_FEATURES if column in feature_columns]
    numeric = [column for column in feature_columns if column not in categorical]

    for column in numeric:
        spine[column] = _num(spine[column]).astype("float64")
    for column in categorical:
        # sklearn's imputer cannot disambiguate pandas' nullable ``pd.NA`` inside
        # object arrays, so categoricals are stored as plain objects with NaN.
        values = spine[column].astype("object")
        spine[column] = values.where(spine[column].notna(), np.nan)

    ordered = ["student_id", "term_name", "program_id", "term_index", "study_term"]
    ordered += [column for column in feature_columns if column not in ordered]
    ordered += [column for column in ANALYSIS_COLUMNS + [TARGET_COLUMN] if column not in ordered]
    spine = spine[ordered].sort_values(["term_name", "student_id"]).reset_index(drop=True)

    meta = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "snapshot_date": str(config["data"]["snapshot_date"]),
        "seed": int(config["project"]["seed"]),
        "terms": terms,
        "census_week": census_week,
        "target": TARGET_COLUMN,
        "positive_rate": round(float(spine[TARGET_COLUMN].mean()), 4),
        "n_features": len(feature_columns),
        "leakage_guard": "current-term outcomes and post-census assessments excluded",
    }
    return FeatureResult(
        frame=spine,
        feature_columns=feature_columns,
        categorical_columns=categorical,
        numeric_columns=numeric,
        meta=meta,
    )


def temporal_split(frame: pd.DataFrame, config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Split by term so the model is always evaluated on a future cohort."""
    test_term = str(config["model"]["test_term"])
    validation_term = str(config["model"]["validation_term"])
    terms = list(config["data"]["terms"])
    order = {term: index for index, term in enumerate(terms)}
    test_index = order.get(test_term, len(terms) - 1)
    validation_index = order.get(validation_term, test_index - 1)

    train = frame[frame["term_name"].map(order) < validation_index]
    validation = frame[frame["term_name"] == validation_term]
    test = frame[frame["term_name"] == test_term]
    return {"train": train.reset_index(drop=True), "validation": validation.reset_index(drop=True), "test": test.reset_index(drop=True)}


def feature_summary(result: FeatureResult) -> pd.DataFrame:
    frame = result.frame
    rows: list[dict[str, Any]] = []
    for group, features in result.groups.items():
        for feature in features:
            if feature not in frame.columns:
                continue
            series = frame[feature]
            numeric = _num(series)
            rows.append(
                {
                    "group": group,
                    "feature": feature,
                    "type": "categorical" if feature in result.categorical_columns else "numeric",
                    "missing_rate": round(float(series.isna().mean()), 4),
                    "unique": int(series.nunique(dropna=True)),
                    "mean": round(float(numeric.mean()), 4) if numeric.notna().any() else None,
                    "std": round(float(numeric.std(ddof=0)), 4) if numeric.notna().any() else None,
                    "min": round(float(numeric.min()), 4) if numeric.notna().any() else None,
                    "max": round(float(numeric.max()), 4) if numeric.notna().any() else None,
                }
            )
    return pd.DataFrame(rows)

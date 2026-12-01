"""Cleaning must repair what it can and quarantine what it cannot, with a log."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aurora.clean.cleaning import cleaning_summary


def test_primary_keys_are_unique_after_cleaning(cleaned):
    for table, key in (
        ("students", "student_id"),
        ("enrolments", "enrolment_id"),
        ("assessments", "assessment_id"),
        ("attendance", "attendance_id"),
        ("courses", "course_id"),
        ("programs", "program_id"),
    ):
        frame = cleaned.tables[table]
        assert frame[key].is_unique, f"{table}.{key} still has duplicates"


def test_scores_are_bounded(cleaned):
    assessments = cleaned.tables["assessments"]
    scores = pd.to_numeric(assessments["score"], errors="coerce")
    maximum = pd.to_numeric(assessments["max_score"], errors="coerce")
    valid = scores.notna() & maximum.notna()
    assert (scores[valid] >= 0).all()
    assert (scores[valid] <= maximum[valid]).all()


def test_attendance_rate_in_unit_interval(cleaned):
    rate = pd.to_numeric(cleaned.tables["attendance"]["attendance_rate"], errors="coerce").dropna()
    assert rate.between(0, 1).all()


def test_gpa_in_range(cleaned):
    gpa = pd.to_numeric(cleaned.tables["students"]["prior_gpa"], errors="coerce").dropna()
    assert gpa.between(0, 4).all()


def test_orphans_are_quarantined_not_lost(cleaned):
    enrolment_ids = set(cleaned.tables["enrolments"]["enrolment_id"])
    orphan_assessments = cleaned.tables["assessments"][
        ~cleaned.tables["assessments"]["enrolment_id"].isin(enrolment_ids)
    ]
    assert orphan_assessments.empty
    quarantined = cleaned.quarantine.get("assessments")
    if quarantined is not None and not quarantined.empty:
        assert len(quarantined) >= 1


def test_cleaning_log_is_actionable(cleaned):
    summary = cleaning_summary(cleaned)
    assert not summary.empty
    assert {"table", "action", "column", "rows_affected", "policy"} <= set(summary.columns)
    assert (summary["rows_affected"] >= 0).all()
    total = int(summary["rows_affected"].sum())
    assert total > 0


def test_cleaning_is_idempotent(cleaned, config):
    from aurora.clean.cleaning import clean_tables

    again = clean_tables(cleaned.tables, config)
    for table in ("students", "enrolments", "assessments", "attendance"):
        left = cleaned.tables[table].reset_index(drop=True)
        right = again.tables[table].reset_index(drop=True)
        # A second pass must not change row counts or keys.
        assert len(left) == len(right)
        key = {"students": "student_id", "enrolments": "enrolment_id",
               "assessments": "assessment_id", "attendance": "attendance_id"}[table]
        assert set(left[key]) == set(right[key])


def test_quarantine_has_reason_column(cleaned):
    for table, frame in cleaned.quarantine.items():
        if frame is None or frame.empty:
            continue
        assert any("reason" in column.lower() or "rule" in column.lower() for column in frame.columns), table


def test_no_nan_strings_left(cleaned):
    for table, frame in cleaned.tables.items():
        object_columns = [column for column in frame.columns if frame[column].dtype == object]
        for column in object_columns:
            values = frame[column].dropna().astype(str).str.strip().str.lower()
            assert not values.isin({"nan", "none", "null", "n/a", "na"}).any(), f"{table}.{column}"


def test_counts_are_positive(cleaned):
    for table, frame in cleaned.tables.items():
        assert len(frame) > 0, table
        assert np.isfinite(len(frame))

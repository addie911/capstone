"""The generated warehouse must be deterministic and internally coherent."""

from __future__ import annotations

import pandas as pd
import pytest

from aurora.synth import generate_warehouse
from aurora.synth.defects import inject_defects


def test_generation_is_deterministic(config):
    first = generate_warehouse(config)
    second = generate_warehouse(config)
    for table in ("students", "enrolments", "assessments", "attendance", "lms_events"):
        pd.testing.assert_frame_equal(first.tables[table], second.tables[table])
    pd.testing.assert_frame_equal(first.outcomes, second.outcomes)


def test_expected_tables_present(raw_tables):
    expected = {
        "students",
        "programs",
        "courses",
        "enrolments",
        "assessments",
        "attendance",
        "lms_events",
        "advising_sessions",
        "support_tickets",
        "finance",
        "term_outcomes",
    }
    assert expected <= set(raw_tables)


def test_referential_integrity(config):
    clean = generate_warehouse(config, apply_defects=False)
    tables = clean.tables
    students = set(tables["students"]["student_id"])
    programs = set(tables["programs"]["program_id"])
    courses = set(tables["courses"]["course_id"])
    enrolments = tables["enrolments"]

    assert set(enrolments["student_id"]) <= students
    assert set(enrolments["course_id"]) <= courses
    assert set(tables["students"]["program_id"]) <= programs

    enrolment_ids = set(enrolments["enrolment_id"])
    for table in ("assessments", "attendance", "lms_events"):
        related = tables[table]
        if "enrolment_id" in related.columns:
            assert set(related["enrolment_id"]) <= enrolment_ids, table


def test_defect_profile_creates_orphans(raw_tables, config):
    """The messy export is supposed to contain broken references for QC to find."""
    clean = generate_warehouse(config, apply_defects=False)
    clean_students = set(clean.tables["students"]["student_id"])
    messy_students = set(raw_tables["students"]["student_id"])
    orphan_enrolments = set(raw_tables["enrolments"]["student_id"]) - messy_students
    assert orphan_enrolments, "no orphan student reference was injected"
    assert clean_students.issuperset(set(clean.tables["enrolments"]["student_id"]))


def test_target_rate_is_realistic(raw_tables):
    outcomes = raw_tables["term_outcomes"]
    rate = float(outcomes["at_risk"].mean())
    assert 0.05 < rate < 0.35, f"at-risk rate {rate:.3f} is implausible"


def test_label_reason_matches_target(raw_tables):
    outcomes = raw_tables["term_outcomes"]
    flagged = outcomes["at_risk"].astype(int) == 1
    assert (outcomes.loc[flagged, "label_reason"] != "on_track").all()
    assert (outcomes.loc[~flagged, "label_reason"] == "on_track").all()


def test_defects_are_injected_and_logged(config):
    clean = generate_warehouse(config, apply_defects=False)
    messy = generate_warehouse(config, apply_defects=True)
    assert messy.defect_log, "no defects were logged"
    # At least one duplicated key should exist in the messy export.
    duplicate_rows = len(messy.tables["students"]) - len(clean.tables["students"])
    assert duplicate_rows > 0


def test_inject_defects_is_repeatable(config):
    clean = generate_warehouse(config, apply_defects=False)
    once, first_log = inject_defects(clean.tables, seed=7, config=config)
    twice, second_log = inject_defects(clean.tables, seed=7, config=config)
    assert first_log == second_log
    for table in once:
        pd.testing.assert_frame_equal(once[table], twice[table])


@pytest.mark.parametrize("table", ["students", "enrolments", "term_outcomes"])
def test_primary_keys_unique_before_defects(config, table):
    clean = generate_warehouse(config, apply_defects=False)
    frames = {**clean.tables, "term_outcomes": clean.outcomes}
    key = {"students": "student_id", "enrolments": "enrolment_id", "term_outcomes": "outcome_id"}[table]
    assert frames[table][key].is_unique

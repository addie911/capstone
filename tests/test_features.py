"""Feature engineering: grain, contract, leakage guard and temporal splits."""

from __future__ import annotations

import pandas as pd
import pytest

from aurora.features import (
    FORBIDDEN_FEATURES,
    all_features,
    assert_no_leakage,
    feature_summary,
    temporal_split,
)


def test_grain_is_one_row_per_student_term(features):
    frame = features.frame
    assert not frame.duplicated(["student_id", "term_name"]).any()


def test_every_declared_feature_is_present(features):
    assert set(all_features()) <= set(features.frame.columns)
    assert features.feature_columns == all_features()


def test_feature_columns_are_unique(features):
    assert len(features.feature_columns) == len(set(features.feature_columns))


def test_no_leakage_in_feature_list(features):
    assert not set(FORBIDDEN_FEATURES) & set(features.feature_columns)
    assert_no_leakage(features.feature_columns)


def test_leakage_guard_rejects_outcomes():
    with pytest.raises(ValueError, match="Leakage guard"):
        assert_no_leakage(["prior_gpa", "term_gpa"])


def test_target_is_binary(features):
    target = features.frame["at_risk"]
    assert set(target.unique()) <= {0, 1}
    assert 0.02 < target.mean() < 0.6


def test_categorical_features_are_objects(features):
    for column in features.categorical_columns:
        assert features.frame[column].dtype == object, column


def test_numeric_features_are_float(features):
    for column in features.numeric_columns:
        assert str(features.frame[column].dtype) == "float64", column


def test_invariants_hold(features):
    frame = features.frame
    assert (frame["early_assessment_count"] >= 0).all()
    assert frame["att_mean"].dropna().between(0, 1).all()
    assert frame["att_sessions_attended"].dropna().le(
        frame["att_sessions_scheduled"].dropna()
    ).all()
    assert frame["core_ratio"].dropna().between(0, 1).all()
    assert frame["balance_ratio"].dropna().between(0, 1).all()
    assert (frame["is_first_term"].isin([0, 1])).all()


def test_first_term_students_have_no_history(features):
    frame = features.frame
    first = frame[frame["study_term"] == 0]
    assert (first["has_prior_term"] == 0).all()
    assert first["prior_term_gpa"].isna().all()


def test_prior_term_features_come_from_the_previous_term(features, cleaned):
    """Guards against shifting history the wrong way and leaking the future."""
    terms = list(features.meta["terms"])
    outcomes = cleaned.tables["term_outcomes"].set_index(["student_id", "term_name"])["term_gpa"]
    scored = features.frame[features.frame["has_prior_term"] == 1]
    assert not scored.empty
    for row in scored.sample(min(120, len(scored)), random_state=0).itertuples(index=False):
        index = terms.index(row.term_name)
        if index == 0:
            continue
        expected = outcomes.get((row.student_id, terms[index - 1]))
        if pd.isna(expected):
            continue
        assert row.prior_term_gpa == pytest.approx(float(expected), abs=1e-6)


def test_temporal_split_is_disjoint_and_ordered(features, config):
    split = temporal_split(features.frame, config)
    train, validation, test = split["train"], split["validation"], split["test"]
    assert not train.empty and not validation.empty and not test.empty
    assert set(train["term_name"]).isdisjoint(set(validation["term_name"]))
    assert set(validation["term_name"]).isdisjoint(set(test["term_name"]))
    assert test["term_name"].unique().tolist() == [config["model"]["test_term"]]
    assert len(train) + len(validation) + len(test) == len(features.frame)


def test_feature_summary_covers_every_feature(features):
    summary = feature_summary(features)
    assert len(summary) == len(features.feature_columns)
    assert summary["missing_rate"].between(0, 1).all()
    assert set(summary["type"]) <= {"numeric", "categorical"}


def test_manifest_is_serialisable(features):
    import json

    manifest = features.to_manifest()
    json.dumps(manifest)
    assert manifest["records_count" if "records_count" in manifest else "rows"] > 0
    assert manifest["census_week"] == 6
    assert manifest["leakage_guard"]


def test_no_future_assessment_columns_leak(features):
    frame = features.frame
    leaked = [column for column in frame.columns if column.lower().startswith("final_")]
    assert leaked == []
    assert "term_gpa" in frame.columns  # present for analysis ...
    assert "term_gpa" not in features.feature_columns  # ... never as a feature
